#!/usr/bin/env python3
"""Diagnostic (real weights, instanttensor): validate the forward-context setup.

Loads target + draft with real weights (instanttensor, fast direct backend),
builds the KV cache config, creates a GPUModelRunner, initializes the KV cache +
metadata builders, builds a CommonAttentionMetadata for a single prefill, builds
per-layer metadata, and runs a tiny forward inside set_forward_context to prove
the path works.

Mirrors the OOM fixes from train_dspark_draft.py:
  - load_format="instanttensor" (real weights, not dummy)
  - _patch_dspark_no_transient_heads: drop the draft's transient embed_tokens/
    lm_head (~2.1 GiB peak GPU) before load_dspark_model re-aliases them
  - _configure_draft_layers: restrict the draft to the first MTP stage so the
    omitted-stage decoder weights are dropped (fewer layers to load)
"""
from __future__ import annotations

import os
import time
from dataclasses import replace

os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
os.environ.setdefault("VLLM_USE_AOT_COMPILE", "0")
os.environ.setdefault("VLLM_EXL3_MODEL_DIR", "/models/dsv4-vision/tp1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "12345")
os.environ.setdefault("DISPLAY_KV_ENABLED", "1")
os.environ.setdefault("DISPLAY_KV_SKIP_PINS", "1")
os.environ.setdefault("DISPLAY_KV_MIN_TOTAL_BYTES", "3603526656")
os.environ.setdefault("DISPLAY_KV_MAX_ORDINARY_BYTES", "2798220288")
os.environ.setdefault("VLLM_EXL3_PREFETCH", "off")
os.environ.setdefault("VLLM_EXL3_MADV_AFTER_H2D", "1")
# The trellis arena packs per-expert trellis tensors into contiguous GPU
# arenas, but the staging fallback (no arena plan) holds them on host first —
# a host-Anon coexistence risk on UMA that OOMs. The training solved this by
# disabling the arena (VLLM_EXL3_TRELLIS_ARENA=0) -> legacy per-expert allocs.
os.environ.setdefault("VLLM_EXL3_TRELLIS_ARENA", "0")


def log(*a):
    print(*a, flush=True)


log("[diag-env] VLLM_EXL3_TRELLIS_ARENA=%s VLLM_EXL3_MADV_AFTER_H2D=%s VLLM_EXL3_PREFETCH=%s INSTANTTENSOR_BACKEND=%s"
    % (os.environ.get("VLLM_EXL3_TRELLIS_ARENA"), os.environ.get("VLLM_EXL3_MADV_AFTER_H2D"),
       os.environ.get("VLLM_EXL3_PREFETCH"), os.environ.get("INSTANTTENSOR_BACKEND")))


def _patch_dspark_no_transient_heads() -> None:
    """Drop the draft's transient embed_tokens/lm_head at construction time."""
    from vllm.models.deepseek_v4.nvidia.dspark import (
        DSparkDeepseekV4Model,
        DSparkDeepseekV4ForCausalLM,
    )
    _orig_model_init = DSparkDeepseekV4Model.__init__

    def _model_init(self, *, vllm_config, prefix=""):
        _orig_model_init(self, vllm_config=vllm_config, prefix=prefix)
        if hasattr(self, "embed_tokens"):
            del self.embed_tokens

    DSparkDeepseekV4Model.__init__ = _model_init

    _orig_lm_init = DSparkDeepseekV4ForCausalLM.__init__

    def _lm_init(self, *, vllm_config, prefix=""):
        _orig_lm_init(self, vllm_config=vllm_config, prefix=prefix)
        if hasattr(self, "lm_head"):
            del self.lm_head

    DSparkDeepseekV4ForCausalLM.__init__ = _lm_init


def _configure_draft_layers(cfg, draft_layers: int) -> None:
    """Restrict the DSpark draft to the first ``draft_layers`` MTP stages."""
    if draft_layers >= 3:
        return
    draft_cfg = cfg.speculative_config.draft_model_config.hf_config
    draft_cfg.n_mtp_layers = draft_layers

    import regex as re
    from vllm.models.deepseek_v4.nvidia.dspark import (
        DSparkDeepseekV4ForCausalLM,
    )

    def _patched(self, name: str) -> str | None:
        m = re.match(r"mtp\.(\d+)\.(.*)", name)
        if m is None:
            return None
        stage = int(m.group(1))
        rest = m.group(2)
        if rest.startswith("confidence_head.") and self.model.confidence_head is None:
            return None
        head_prefixes = (
            "norm.", "hc_head_fn", "hc_head_base", "hc_head_scale",
            "markov_head.", "confidence_head.",
        )
        if rest.startswith(("main_proj.", "main_norm.")) or rest.startswith(head_prefixes):
            return f"model.{rest}"
        if stage >= self.model.num_dspark_layers:
            return None
        return f"model.layers.{stage}.{rest}"

    DSparkDeepseekV4ForCausalLM._remap_dspark_name = _patched


def build_engine_args(target, draft, max_len, kv_mem):
    from vllm.engine.arg_utils import EngineArgs

    spec = {
        "method": "dspark",
        "model": draft,
        "num_speculative_tokens": 5,
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "standard",
        "attention_backend": "B12X",
        "enable_adaptive_verification": True,
    }
    return EngineArgs(
        model=target, tokenizer=target, trust_remote_code=True,
        tokenizer_mode="deepseek_v4", load_format="instanttensor",
        quantization="exl3", dtype="bfloat16", kv_cache_dtype="nvfp4_ds_mla",
        max_model_len=max_len, block_size=256, gpu_memory_utilization=0.925,
        max_num_seqs=1, max_num_batched_tokens=max_len,
        max_cudagraph_capture_size=6, cudagraph_capture_sizes=[6],
        enable_prefix_caching=False,
        enable_chunked_prefill=True, skip_mm_profiling=True,
        limit_mm_per_prompt={"image": 0},
        attention_backend="B12X",
        moe_backend="b12x", linear_backend="b12x",
        speculative_config=spec,
        compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE", "custom_ops": ["all"]},
        served_model_name="deepseek-v4-flash-vision-exp",
        reasoning_parser="deepseek_v4",
        kv_cache_memory_bytes=kv_mem,
    )


def main():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.config import set_current_vllm_config
    from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model

    import vllm.models.deepseek_v4.nvidia.model as model_mod
    # The training stack (B12X) uses nvfp4_ds_mla and selects
    # DeepseekV4FlashMLAAttention (use_fp8_ds_mla_layout=True), so the SWA
    # cache is the packed uint8 fp8_ds_mla layout and the fused insert takes
    # the uint8 branch. The FlashInfer class has use_fp8_ds_mla_layout=False,
    # which makes the SWA cache bf16 and hits the plain-row shape assertion.
    # Force the same FlashMLA class the training uses.
    from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
    _orig_select = model_mod._select_dsv4_attn_cls

    def _patched_select(vllm_config):
        cd = None
        if vllm_config.cache_config is not None:
            cd = vllm_config.cache_config.cache_dtype
        if cd == "nvfp4_ds_mla":
            return DeepseekV4FlashMLAAttention
        return _orig_select(vllm_config)

    model_mod._select_dsv4_attn_cls = _patched_select
    args = build_engine_args("/models/dsv4-vision/tp1", "/models/dsv4-vision/dspark-draft-k64", 2048, 0)
    cfg = args.create_engine_config()
    _configure_draft_layers(cfg, 1)
    _patch_dspark_no_transient_heads()

    init_distributed_environment(
        world_size=1, rank=0, distributed_init_method="env://",
        local_rank=0, backend="nccl",
    )
    with set_current_vllm_config(cfg):
        initialize_model_parallel(1, 1, 1)
        log("loading target (real weights, instanttensor)...")
        t0 = time.time()
        target_model = get_model(vllm_config=cfg)
        log(f"target loaded in {time.time()-t0:.1f}s")
        log("loading draft (real weights, instanttensor)...")
        t0 = time.time()
        draft_model = load_dspark_model(target_model, cfg)
        log(f"draft loaded in {time.time()-t0:.1f}s")

    fwd = cfg.compilation_config.static_forward_context
    log(f"static_forward_context: {len(fwd)} entries")
    # Show layer-0 attention sub-layers (target + draft).
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.config import get_layers_from_vllm_config
    attn_layers = get_layers_from_vllm_config(cfg, AttentionLayerBase)
    log(f"AttentionLayerBase layers: {len(attn_layers)}")
    layer0_keys = [k for k in attn_layers if "layers.0." in k]
    log("layer 0 attention sub-layers:")
    for k in sorted(layer0_keys):
        m = attn_layers[k]
        spec = m.get_kv_cache_spec(cfg)
        log(f"  {k} -> {type(m).__name__} | kv_spec={type(spec).__name__ if spec else None}")

    # Build kv_cache_spec dict
    kv_cache_spec = {}
    for layer_name, m in attn_layers.items():
        if spec := m.get_kv_cache_spec(cfg):
            kv_cache_spec[layer_name] = spec

    log("kv_cache_spec entries (first 20):")
    for i, (ln, sp) in enumerate(kv_cache_spec.items()):
        if i >= 20:
            break
        log(f"  {ln} -> {type(sp).__name__} block_size={getattr(sp, 'block_size', None)} page_size={getattr(sp, 'page_size_bytes', None)}")
    # Inspect the indexer.k_cache spec (the unification blocker).
    for ln, sp in kv_cache_spec.items():
        if ln.endswith("attn.indexer.k_cache"):
            log(f"  INDEXER {ln}: {type(sp).__name__} block_size={getattr(sp, 'block_size', None)} page={sp.page_size_bytes} num_states={sp.get_num_kernel_states(sp.block_size)} state_content_bytes={sp.state_content_size_bytes} head_size={getattr(sp, 'head_size', None)} head_size_v={getattr(sp, 'head_size_v', None)} tokens_per_state={getattr(sp, 'tokens_per_state', None)} dtype={getattr(sp, 'dtype', None)}")
            break

    # Resolve the KV cache layout (the engine core does this normally). The
    # serving stack (B12X) uses a block-compact layout (LBHNC/BLHNC); the
    # FlashInfer backend accepts any layout. The heterogeneous page sizes need
    # a block-outermost layout for `_get_packed_kv_cache_groups` to pack them,
    # so use BLHNC.
    cfg.cache_config.kv_cache_layout = "BLHNC"

    from vllm.v1.core.kv_cache_utils import (
        get_kv_cache_groups, get_kv_cache_config_from_groups,
        _get_kv_cache_bytes_per_block, _get_packed_kv_cache_groups,
        _get_kv_cache_groups_uniform_page_size,
    )
    from vllm.v1.core.kv_cache_utils import unify_kv_cache_spec_page_size
    from vllm.v1.kv_cache_interface import HiddenStateCacheSpec

    hidden_specs = {k: v for k, v in kv_cache_spec.items() if isinstance(v, HiddenStateCacheSpec)}
    filtered_spec = {k: v for k, v in kv_cache_spec.items() if not isinstance(v, HiddenStateCacheSpec)}
    log(f"hidden_specs={len(hidden_specs)} filtered_spec={len(filtered_spec)}")
    page_sizes = {sp.page_size_bytes for sp in filtered_spec.values()}
    log(f"page_sizes ({len(page_sizes)}): {sorted(page_sizes)}")
    packed = _get_packed_kv_cache_groups(cfg, filtered_spec)
    log(f"_get_packed_kv_cache_groups -> {'None' if packed is None else len(packed)}")
    if packed:
        for i, g in enumerate(packed):
            log(f"  packed group {i}: layers={g.layer_names[:3]}...{len(g.layer_names)} | spec={type(g.kv_cache_spec).__name__}")
    try:
        unified = unify_kv_cache_spec_page_size(filtered_spec)
        log(f"unify_kv_cache_spec_page_size -> {len(unified)} specs")
    except (NotImplementedError, AssertionError) as e:
        log(f"unify_kv_cache_spec_page_size -> {type(e).__name__}: {e}")
        # Replicate the EXACT branch logic to find the offending spec.
        from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec, MambaSpec
        max_page_size = max(sp.page_size_bytes for sp in filtered_spec.values())
        log(f"  max_page_size={max_page_size}")
        for ln, sp in filtered_spec.items():
            if sp.page_size_bytes == max_page_size:
                continue
            if isinstance(sp, MambaSpec):
                new_spec = replace(sp, page_size_padded=max_page_size)
                log(f"  {ln}: MAMBA -> new_page={new_spec.page_size_bytes} (expected {max_page_size})")
            elif max_page_size % sp.page_size_bytes == 0:
                ratio = max_page_size // sp.page_size_bytes
                new_block = sp.block_size * ratio
                new_spec = replace(sp, block_size=new_block)
                log(f"  {ln}: page={sp.page_size_bytes} block={sp.block_size} -> new_block={new_block} new_page={new_spec.page_size_bytes} (expected {max_page_size})")
            elif isinstance(sp, AttentionSpec) and not isinstance(sp, MLAAttentionSpec):
                new_spec = replace(sp, page_size_padded=max_page_size)
                log(f"  {ln}: page={sp.page_size_bytes} block={sp.block_size} PAD -> new_page={new_spec.page_size_bytes} (expected {max_page_size})")
            else:
                log(f"  {ln}: page={sp.page_size_bytes} block={sp.block_size} NOT divisible -> would raise NotImplementedError")
    groups = get_kv_cache_groups(cfg, kv_cache_spec)
    log(f"kv_cache_groups: {len(groups)}")
    for i, g in enumerate(groups):
        log(f"  group {i}: layers={g.layer_names[:3]}...{len(g.layer_names)} | spec={type(g.kv_cache_spec).__name__} block_size={getattr(g.kv_cache_spec, 'block_size', None)}")

    bs = groups[0].kv_cache_spec.block_size if groups else 256
    num_blocks = (2048 + bs - 1) // bs
    layout = cfg.cache_config.get_resolved_kv_cache_layout()
    log(f"resolved_kv_cache_layout={layout.name}")
    # Instrument _get_kv_cache_bytes_per_block to reveal the alignment lcm.
    import math
    from vllm.v1.core.kv_cache_utils import _get_per_layer_spec, _get_layer_block_stride
    alignments = []
    for group in groups:
        for layer_name in group.layer_names:
            sp = _get_per_layer_spec(group, layer_name)
            alignments.append(sp.get_block_stride_alignment())
    log(f"  block_stride_alignments: {[getattr(a, 'base', a) for a in alignments]}")
    log(f"  lcm={math.lcm(*[getattr(a, 'base', a) for a in alignments])}")
    for group in groups:
        per_layer_pages = [_get_per_layer_spec(group, ln).page_size_bytes for ln in group.layer_names]
        log(f"  group sum pages: layers={len(group.layer_names)} sum={sum(per_layer_pages)} pages={sorted(set(per_layer_pages))}")
    bytes_per_block = _get_kv_cache_bytes_per_block(groups, layout)
    available_memory = num_blocks * bytes_per_block
    log(f"bytes_per_block={bytes_per_block} num_blocks={num_blocks} available_memory={available_memory}")
    kv_cache_config = get_kv_cache_config_from_groups(cfg, groups, available_memory)
    log(f"kv_cache_config.num_blocks={kv_cache_config.num_blocks} tensors={len(kv_cache_config.kv_cache_tensors)}")

    # Create GPUModelRunner and initialize the KV cache + metadata builders.
    # NOTE: we do NOT call runner.load_model() -- the target/draft are already
    # loaded (and registered in the shared compilation_config), and load_model
    # would try to load the drafter AGAIN, hitting a duplicate layer name.
    import torch
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    device = torch.device("cuda")
    runner = GPUModelRunner(cfg, device)
    log("created GPUModelRunner")
    # The drafter is already loaded by load_dspark_model (its layers are
    # registered in the shared compilation_config). Wire it into the runner so
    # initialize_kv_cache's drafter.initialize_attn_backend can find the draft
    # attention layers without re-loading the model (which would duplicate names).
    all_attn_layers = get_layers_from_vllm_config(cfg, AttentionLayerBase)
    runner.drafter.model = draft_model
    runner.drafter._draft_attn_layer_names = {
        name
        for name in all_attn_layers
        if not name.startswith("language_model.")
        and all_attn_layers[name].get_kv_cache_spec(cfg) is not None
    }
    log(f"draft_attn_layer_names: {len(runner.drafter._draft_attn_layer_names)}")
    for name in sorted(runner.drafter._draft_attn_layer_names):
        sp = all_attn_layers[name].get_kv_cache_spec(cfg)
        log(f"  draft layer {name} -> {type(sp).__name__} block_size={getattr(sp, 'block_size', None)}")
    # Show which kv_cache_group each draft attention layer falls into.
    for gid, g in enumerate(groups):
        draft_in_group = [n for n in g.layer_names if not n.startswith("language_model.")]
        if draft_in_group:
            log(f"  group {gid} draft layers: {draft_in_group}")
    # The draft's swa_cache layers span kv_cache_groups 0 and 1, but
    # EagleProposer.initialize_attn_backend asserts they all belong to one group.
    # The target's attn_groups (built by GPUModelRunner.initialize_attn_backend)
    # already include the draft layers (because the groups' layer_names contain
    # them), so we bypass the drafter's own initialize_attn_backend entirely.
    runner.drafter.initialize_attn_backend = lambda kv_cache_config, kernel_block_sizes: None
    # Patch the allocate_kv_cache reference that gpu_model_runner actually uses.
    import vllm.v1.worker.gpu_model_runner as _gmr
    _orig_allocate = _gmr.allocate_kv_cache
    def _patched_allocate(kv_cache_config, device, layout, kernel_block_sizes=None):
        kv_caches = _orig_allocate(kv_cache_config, device, layout, kernel_block_sizes)
        for name, t in kv_caches.items():
            if name.endswith("attn.swa_cache"):
                log(f"  [alloc] {name}: shape={tuple(t.shape)} strides={tuple(t.stride())} offset={t.storage_offset()}")
                break
        return kv_caches
    _gmr.allocate_kv_cache = _patched_allocate

    import vllm.v1.worker.utils as _wutils
    from vllm.v1.kv_cache_interface import compute_layer_kv_cache_shape_bytes
    _orig_create_views = _wutils.create_kv_cache_views
    def _patched_create_views(raw, spec, num_blocks, layout, kv_cache_tensor, kernel_block_size=None):
        shape_bytes = compute_layer_kv_cache_shape_bytes(spec, num_blocks, kernel_block_size)
        ratio = shape_bytes[0] // num_blocks
        if kernel_block_size is not None and any(n.endswith("attn.swa_cache") for n in kv_cache_tensor.layers):
            log(f"  [views] spec.block_size={getattr(spec, 'block_size', None)} kernel_block_size={kernel_block_size} num_blocks={num_blocks} shape_bytes={shape_bytes} ratio={ratio} layer_stride={kv_cache_tensor.layer_stride} block_stride={kv_cache_tensor.block_stride}")
        return _orig_create_views(raw, spec, num_blocks, layout, kv_cache_tensor, kernel_block_size)
    _wutils.create_kv_cache_views = _patched_create_views

    runner.initialize_kv_cache(kv_cache_config)
    log("initialized kv cache")
    log(f"kernel_block_sizes={getattr(runner, '_kernel_block_sizes', None)}")
    for t in kv_cache_config.kv_cache_tensors:
        log(f"  tensor layers={t.layers[:2]}...{len(t.layers)} layer_stride={t.layer_stride} block_stride={t.block_stride} offset={t.offset} size={t.size}")
    swa_pool = all_attn_layers["language_model.model.layers.0.attn.swa_cache"].kv_cache
    log(f"  swa_pool stride(0)={swa_pool.stride(0)} stride(-2)={swa_pool.stride(-2)} shape={tuple(swa_pool.shape)}")
    log(f"attn_groups: {len(runner.attn_groups)} groups")
    for gid, groups_ in enumerate(runner.attn_groups):
        for ag in groups_:
            log(f"  gid={gid} backend={ag.backend.get_name()} layers={ag.layer_names[:2]}...{len(ag.layer_names)} builders={len(ag.metadata_builders)}")

    # Build a CommonAttentionMetadata for a single prefill of 8 tokens.
    from vllm.v1.attention.backend import CommonAttentionMetadata
    n = 8
    cm = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, n], dtype=torch.int32, device=device),
        query_start_loc_cpu=torch.tensor([0, n], dtype=torch.int32),
        seq_lens=torch.tensor([n], dtype=torch.int32, device=device),
        seq_lens_cpu_upper_bound=torch.tensor([n], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=n,
        max_query_len=n,
        max_seq_len=n,
        block_table_tensor=torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        slot_mapping=torch.arange(n, dtype=torch.int64, device=device),
        causal=True,
        is_prefilling=torch.tensor([True], dtype=torch.bool, device=device),
        positions=torch.arange(n, dtype=torch.int64, device=device),
    )

    attn_metadata = {}
    for gid, groups_ in enumerate(runner.attn_groups):
        for ag in groups_:
            meta = ag.build_metadata(cm, 0)
            for layer_name in ag.layer_names:
                attn_metadata[layer_name] = meta
    log(f"built attn_metadata for {len(attn_metadata)} layer names")

    # Run a tiny forward inside set_forward_context.
    from vllm.forward_context import set_forward_context
    from vllm.config import get_layers_from_vllm_config as _gl
    inner = target_model.get_language_model().model
    ids = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long, device=device)
    positions = torch.arange(n, dtype=torch.long, device=device)
    # Inspect the swa_cache kv tensor + metadata block_size before the forward.
    swa_layer = all_attn_layers["language_model.model.layers.0.attn.swa_cache"]
    swa_meta = attn_metadata["language_model.model.layers.0.attn.swa_cache"]
    log(f"  swa_kv_cache shape={tuple(swa_layer.kv_cache.shape)} dtype={swa_layer.kv_cache.dtype}")
    log(f"  swa_meta.block_size={getattr(swa_meta, 'block_size', None)} head_dim={swa_layer.head_dim}")
    log(f"  swa_meta.slot_mapping={getattr(swa_meta, 'slot_mapping', None)}")
    with set_forward_context(attn_metadata, cfg, num_tokens=n, slot_mapping=attn_metadata):
        try:
            hidden = inner(ids, positions, None, None)
        except Exception as e:
            log(f"forward FAILED: {type(e).__name__}: {e}")
            # Dump o_proj shapes for the failing layer.
            for ln, m in all_attn_layers.items():
                if ln.endswith("attn") and hasattr(m, "wo_a") and hasattr(m, "_einsum_recipe"):
                    log(f"  oproj {ln}: recipe={getattr(m, '_einsum_recipe', None)} "
                        f"tma={getattr(m, '_tma_aligned_scales', None)} "
                        f"wo_a.weight={tuple(m.wo_a.weight.shape)} "
                        f"wo_a.weight_scale={tuple(getattr(m.wo_a, 'weight_scale', getattr(m.wo_a, 'weight_scale_inv', None)).shape) if hasattr(m.wo_a, 'weight_scale') or hasattr(m.wo_a, 'weight_scale_inv') else None} "
                        f"n_groups={m.n_local_groups} o_lora_rank={m.o_lora_rank} "
                        f"head_dim={m.head_dim}")
            raise
    log(f"forward OK: hidden shape={hidden[0].shape if isinstance(hidden, tuple) else hidden.shape}")

    log("DONE")


if __name__ == "__main__":
    main()
