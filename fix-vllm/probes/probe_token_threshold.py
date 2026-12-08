#!/usr/bin/env python3
"""Find the token-count threshold where the target's raw forward crashes.

Run INSIDE the vllm-servetest container. Loads the target + draft once, then
runs the target model's raw forward for increasing token counts, reporting the
first failure. Also tries gpu_mem=0.9 vs 0.925.
"""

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


def run_for(target_model, draft_model, inner, cfg, n, fctx):
    from vllm.forward_context import set_forward_context
    ids = list(range(1, n + 1))
    ids_t = torch.tensor(ids, dtype=torch.long, device="cuda")
    positions = torch.arange(n, dtype=torch.long, device="cuda")
    attn_metadata = T.build_attn_metadata(fctx["runner"], n, fctx["bs"])
    with torch.no_grad():
        with set_forward_context(attn_metadata, fctx["cfg"], num_tokens=n, slot_mapping=attn_metadata):
            hidden, aux = inner(ids_t, positions, None, None)
    return hidden


def main():
    gpu_mem = float(os.environ.get("GPU_MEM", "0.9"))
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

    for n in (7, 8, 12, 16, 17, 18, 24, 32, 48, 64):
        try:
            h = run_for(target_model, draft_model, inner, cfg, n, fctx)
            print(f"[OK] n={n} hidden={tuple(h.shape)}", flush=True)
        except Exception as e:
            print(f"[FAIL] n={n}: {type(e).__name__}: {e}", flush=True)
            break


if __name__ == "__main__":
    main()
