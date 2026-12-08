#!/usr/bin/env python3
"""Pinpoint the exact faulting op inside layer 2 for the second n=8 forward."""

from __future__ import annotations

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "drafter-training", "scripts"))
import torch

os.environ.setdefault("VLLM_EXL3_MODEL_DIR", "/models/tp1")
os.environ.setdefault("VLLM_EXL3_TOTAL_LAYERS", "43")
os.environ.setdefault("VLLM_EXL3_PREFETCH", "off")
os.environ.setdefault("VLLM_EXL3_MADV_AFTER_H2D", "1")
os.environ.setdefault("VLLM_EXL3_TRELLIS_ARENA", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "3600")
os.environ.setdefault("INSTANTTENSOR_BACKEND", "BUFFERED")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "12345")

try:
    import train_dspark_draft as T
except ImportError:
    print("probe needs ../drafter-training/scripts (not in this repo)", file=sys.stderr)
    sys.exit(1)


def wrap_mhc(module_name):
    import vllm.model_executor.kernels.mhc.tilelang as mhc
    orig = getattr(mhc, module_name)

    def wrapper(*args, **kwargs):
        print(f"[mhc {module_name}] enter", flush=True)
        try:
            out = orig(*args, **kwargs)
            print(f"[mhc {module_name}] ok", flush=True)
            return out
        except Exception as e:
            print(f"[mhc {module_name}] FAIL {type(e).__name__}: {e}", flush=True)
            raise
    return wrapper


def main():
    gpu_mem = 0.9
    target = "/models/tp1"
    draft = "/models/dspark-draft-distilled-r2"
    max_len = 64
    kv_mem = 0
    draft_layers = 3

    target_model, draft_model, tokenizer, inner, cfg = T.load_models(
        target, draft, max_len, kv_mem, draft_layers, skip_draft=False, gpu_mem=gpu_mem
    )
    print("models loaded", flush=True)
    fctx = T.setup_forward_context(target_model, draft_model, cfg, max_len)
    print("fctx ready", flush=True)

    import vllm.model_executor.kernels.mhc.tilelang as mhc
    mhc.mhc_pre_tilelang = wrap_mhc("mhc_pre_tilelang")
    mhc.mhc_pre_broadcast_tilelang = wrap_mhc("mhc_pre_broadcast_tilelang")
    mhc.mhc_fused_post_pre_tilelang = wrap_mhc("mhc_fused_post_pre_tilelang")
    mhc.mhc_post_tilelang = wrap_mhc("mhc_post_tilelang")

    # Wrap layer 0/1/2 ffn forward.
    for li in (0, 1, 2):
        lf = inner.layers[li].ffn
        orig = lf.forward
        def make_ffn_wrapper(orig=orig, li=li):
            def wrapper(*args, **kwargs):
                print(f"[layer{li} ffn] enter", flush=True)
                try:
                    out = orig(*args, **kwargs)
                    print(f"[layer{li} ffn] ok", flush=True)
                    return out
                except Exception as e:
                    print(f"[layer{li} ffn] FAIL {type(e).__name__}: {e}", flush=True)
                    raise
            return wrapper
        lf.forward = make_ffn_wrapper()

    # Patch the model's MHC module reference so the module-level wraps take effect.
    import vllm.models.deepseek_v4.nvidia.model as model_mod
    for name in ("mhc_pre_tilelang", "mhc_pre_broadcast_tilelang", "mhc_fused_post_pre_tilelang", "mhc_post_tilelang"):
        setattr(model_mod, name, getattr(mhc, name))

    # Wrap layer 2's indexer and its compressor.
    attn2 = inner.layers[2].attn
    if attn2.indexer is not None:
        orig_idx_fwd = attn2.indexer.forward
        def idx_wrapper(*args, **kwargs):
            print("[layer2 indexer] enter", flush=True)
            try:
                out = orig_idx_fwd(*args, **kwargs)
                print("[layer2 indexer] ok", flush=True)
                return out
            except Exception as e:
                print(f"[layer2 indexer] FAIL {type(e).__name__}: {e}", flush=True)
                raise
        attn2.indexer.forward = idx_wrapper
        icomp = attn2.indexer.compressor
        orig_icomp_fwd = icomp.forward
        def icomp_wrapper(*args, **kwargs):
            print("[layer2 indexer compressor] enter", flush=True)
            try:
                out = orig_icomp_fwd(*args, **kwargs)
                print("[layer2 indexer compressor] ok", flush=True)
                return out
            except Exception as e:
                print(f"[layer2 indexer compressor] FAIL {type(e).__name__}: {e}", flush=True)
                raise
        icomp.forward = icomp_wrapper
        # Wrap the compressor's inner kernels.
        import vllm.models.deepseek_v4.compressor as comp_mod
        import vllm.models.deepseek_v4.common.ops.fused_compress_quant_cache as fcq_mod
        for name in ("_SAVE_PARTIAL_STATES_KERNEL",):
            orig = getattr(comp_mod, name)
            def make_comp_wrapper(orig=orig, name=name):
                def wrapper(*args, **kwargs):
                    print(f"[comp kernel {name}] enter", flush=True)
                    try:
                        out = orig(*args, **kwargs)
                        print(f"[comp kernel {name}] ok", flush=True)
                        return out
                    except Exception as e:
                        print(f"[comp kernel {name}] FAIL {type(e).__name__}: {e}", flush=True)
                        raise
                return wrapper
            setattr(comp_mod, name, make_comp_wrapper())
        for name in ("compress_norm_rope_store_triton",):
            orig = getattr(fcq_mod, name)
            def make_fcq_wrapper(orig=orig, name=name):
                def wrapper(*args, **kwargs):
                    print(f"[comp kernel {name}] enter", flush=True)
                    try:
                        out = orig(*args, **kwargs)
                        print(f"[comp kernel {name}] ok", flush=True)
                        return out
                    except Exception as e:
                        print(f"[comp kernel {name}] FAIL {type(e).__name__}: {e}", flush=True)
                        raise
                return wrapper
            setattr(fcq_mod, name, make_fcq_wrapper())
            setattr(comp_mod, name, make_fcq_wrapper())

    def run_fwd(n, tag):
        ids = list(range(1, n + 1))
        ids_t = torch.tensor(ids, dtype=torch.long, device="cuda")
        positions = torch.arange(n, dtype=torch.long, device="cuda")
        attn_metadata = T.build_attn_metadata(fctx["runner"], n, fctx["bs"])
        # Inspect the indexer compressor's state_cache + block_table.
        icomp = inner.layers[2].attn.indexer.compressor
        state_cache = icomp.state_cache.kv_cache
        sm = attn_metadata[icomp.state_cache.prefix]
        print(
            f"[dbg {tag}] bs={fctx['bs']} state_cache={tuple(state_cache.shape)} "
            f"state_block_size={sm.block_size} block_table={sm.block_table.tolist()} "
            f"slot_mapping={sm.slot_mapping.tolist()}",
            flush=True,
        )
        # Print all groups' block sizes.
        for gi, g in enumerate(fctx["runner"].attn_groups):
            for ag in g:
                print(
                    f"[dbg {tag}] group{gi} layers={list(ag.layer_names)} "
                    f"block_size={ag.kv_cache_spec.block_size}",
                    flush=True,
                )
        from vllm.forward_context import set_forward_context
        with torch.no_grad():
            with set_forward_context(attn_metadata, fctx["cfg"], num_tokens=n, slot_mapping=attn_metadata):
                hidden, aux = inner(ids_t, positions, None, None)
        print(f"DONE {tag}", flush=True)

    run_fwd(8, "n=8 first")
    run_fwd(7, "n=7")
    run_fwd(8, "n=8 second")


if __name__ == "__main__":
    main()
