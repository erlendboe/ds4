import os
import sys
import torch

os.environ.setdefault("VLLM_EXL3_MODEL_DIR", "/models/tp1")
os.environ.setdefault("VLLM_EXL3_TOTAL_LAYERS", "43")
os.environ.setdefault("VLLM_EXL3_PREFETCH", "off")
os.environ.setdefault("VLLM_EXL3_MADV_AFTER_H2D", "1")
os.environ.setdefault("VLLM_EXL3_TRELLIS_ARENA", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "3600")

from vllm import LLM
from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj
from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.utils.deep_gemm import get_col_major_tma_aligned_tensor

def main():
    llm = LLM(
        model="/models/tp1",
        tokenizer="/models/tp1",
        spec_model="/models/dspark-draft-distilled-r2",
        spec_tokens=1,
        enforce_eager=True,
        max_model_len=64,
        load_format="instanttensor",
        quantization="exl3",
        dtype="bfloat16",
        kv_cache_dtype="fp8_ds_mla",
        attention_backend="B12X",
        moe_backend="b12x",
        linear_backend="b12x",
        gpu_memory_utilization=0.925,
        skip_mm_profiling=True,
        limit_mm_per_prompt={"image": 0},
    )
    print("LLM created", flush=True)

    # find the spec model
    model_runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    spec = model_runner.speculator.model
    print("spec_model:", type(spec), flush=True)

    layer0 = spec.model.layers[0]
    attn = layer0.attn
    print("attn type:", type(attn), flush=True)
    wo_a = attn.wo_a
    wo_b = attn.wo_b
    print("wo_a.weight dtype:", wo_a.weight.dtype, "shape:", wo_a.weight.shape, flush=True)
    print("wo_a.weight.requires_grad:", wo_a.weight.requires_grad, flush=True)
    print("has weight_scale:", hasattr(wo_a, "weight_scale"), "has weight_scale_inv:", hasattr(wo_a, "weight_scale_inv"), flush=True)

    # make wo_a trainable for the probe
    wo_a.weight.requires_grad_(True)
    ws = wo_a.weight_scale if hasattr(wo_a, "weight_scale") else wo_a.weight_scale_inv
    print("weight_scale dtype:", ws.dtype, "shape:", ws.shape, flush=True)
    if ws.is_floating_point():
        ws.requires_grad_(True)

    # random o
    n_tokens = 2
    n_local_heads = attn.n_local_heads
    head_dim = attn.head_dim
    o = torch.randn(n_tokens, n_local_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(n_tokens, dtype=torch.long, device="cuda")

    print("n_local_heads:", n_local_heads, "n_local_groups:", attn.n_local_groups, flush=True)
    print("head_dim:", head_dim, "nope_head_dim:", attn.nope_head_dim, "rope_head_dim:", attn.rope_head_dim, flush=True)
    print("einsum_recipe:", attn._einsum_recipe, "tma_aligned_scales:", attn._tma_aligned_scales, flush=True)

    out = deep_gemm_fp8_o_proj(
        o,
        positions,
        attn.rotary_emb.cos_sin_cache,
        wo_a,
        wo_b,
        n_groups=attn.n_local_groups,
        heads_per_group=attn.n_local_heads // attn.n_local_groups,
        nope_dim=attn.nope_head_dim,
        rope_dim=attn.rope_head_dim,
        o_lora_rank=attn.o_lora_rank,
        einsum_recipe=attn._einsum_recipe,
        tma_aligned_scales=attn._tma_aligned_scales,
    )
    print("out:", out.shape, "requires_grad:", out.requires_grad, flush=True)
    print("wo_a.weight.requires_grad:", wo_a.weight.requires_grad, flush=True)

    # backward
    if out.requires_grad:
        out.sum().backward()
        print("wo_a.weight.grad:", None if wo_a.weight.grad is None else wo_a.weight.grad.shape, flush=True)
        if ws.is_floating_point():
            print("weight_scale.grad:", None if ws.grad is None else ws.grad.shape, flush=True)

if __name__ == "__main__":
    main()
