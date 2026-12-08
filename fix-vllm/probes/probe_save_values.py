#!/usr/bin/env python3
"""Probe: run _save_draft then verify every saved tensor against the original
checkpoint (keys + shapes + values). Run INSIDE the vllm-servetest container."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "drafter-training", "scripts"))

os.environ.setdefault("VLLM_EXL3_MODEL_DIR", "/models/tp1")
os.environ.setdefault("VLLM_EXL3_TOTAL_LAYERS", "43")
os.environ.setdefault("VLLM_EXL3_PREFETCH", "off")
os.environ.setdefault("VLLM_EXL3_MADV_AFTER_H2D", "1")
os.environ.setdefault("VLLM_EXL3_TRELLIS_ARENA", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("INSTANTTENSOR_BACKEND", "BUFFERED")
os.environ.setdefault("DISPLAY_KV_ENABLED", "1")
os.environ.setdefault("DISPLAY_KV_SKIP_PINS", "1")
os.environ.setdefault("DISPLAY_KV_MIN_TOTAL_BYTES", "3603526656")
os.environ.setdefault("DISPLAY_KV_MAX_ORDINARY_BYTES", "2798220288")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "12345")

try:
    import train_dspark_draft as T
except ImportError:
    print("probe needs ../drafter-training/scripts (not in this repo)", file=sys.stderr)
    sys.exit(1)
import torch
from safetensors import safe_open
from safetensors.torch import save_file
import tempfile

def main():
    target = "/models/dsv4-vision/tp1"
    draft = "/models/dsv4-vision/dspark-draft-distilled-r2"
    max_len = 32
    kv_mem = 0
    draft_layers = 3

    target_model, draft_model, tokenizer, inner, cfg = T.load_models(
        target, draft, max_len, kv_mem, draft_layers, skip_draft=False
    )
    print("models loaded", flush=True)

    tmp = tempfile.mkdtemp(prefix="ds4-saveval-")
    T._save_draft(draft_model, tmp, None)
    print(f"saved to {tmp}", flush=True)

    # Read saved tensors
    saved = {}
    with safe_open(tmp + "/dspark-draft.safetensors", framework="pt", device="cpu") as f:
        for k in f.keys():
            saved[k] = f.get_tensor(k)
    print(f"saved tensors: {len(saved)}", flush=True)

    # Read original checkpoint
    orig = {}
    with safe_open("/models/dsv4-vision/dspark-draft-distilled-r2/dspark-draft.safetensors",
                   framework="pt", device="cpu") as f:
        for k in f.keys():
            orig[k] = f.get_tensor(k)
    print(f"orig tensors: {len(orig)}", flush=True)

    # Compare
    bad = []
    for k in sorted(saved):
        if k not in orig:
            bad.append(f"EXTRA {k}")
            continue
        sv = saved[k]
        og = orig[k]
        if sv.shape != og.shape:
            bad.append(f"SHAPE {k}: saved={list(sv.shape)} orig={list(og.shape)}")
            continue
        if sv.dtype != og.dtype:
            bad.append(f"DTYPE {k}: saved={sv.dtype} orig={og.dtype}")
            continue
        if not torch.equal(sv, og):
            d = (sv.to(torch.float32) - og.to(torch.float32)).abs()
            bad.append(f"VALUE {k}: maxdiff={d.max().item()} ndiff={(d != 0).sum().item()}")
    for k in sorted(orig):
        if k not in saved:
            bad.append(f"MISSING {k}")

    if bad:
        print(f"BAD count={len(bad)}", flush=True)
        for b in bad[:30]:
            print("  " + b, flush=True)
    else:
        print("ALL MATCH", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
