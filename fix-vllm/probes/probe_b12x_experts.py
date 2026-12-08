#!/usr/bin/env python3
"""Probe: inspect the B12x prepared experts inside the loaded draft model.

Run INSIDE the vllm-servetest container (GPU).
"""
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

    model = draft_model.model
    layers = list(model.layers)
    for i, layer in enumerate(layers):
        re = layer.ffn.experts.routed_experts
        print(f"--- layer[{i}] ---", flush=True)
        # B12x prepared experts
        prep = getattr(re, "_b12x_prepared_experts", None)
        print(f"  has _b12x_prepared_experts: {prep is not None}", flush=True)
        if prep is not None:
            impl = prep
            for attr in ("w1_fp4", "w1_blockscale", "w2_fp4", "w2_blockscale"):
                t = getattr(impl, attr, None)
                if t is None:
                    print(f"  {attr}: None", flush=True)
                else:
                    print(f"  {attr}: shape={list(t.shape)} dtype={t.dtype} device={t.device}", flush=True)
            # quant_config
            qc = getattr(re, "quant_config", None)
            print(f"  quant_config type: {type(qc).__name__}", flush=True)
            if qc is not None:
                for attr in ("_w1", "_w2"):
                    desc = getattr(qc, attr, None)
                    if desc is not None:
                        print(f"  qc.{attr}: dtype={getattr(desc,'dtype',None)} shape={getattr(desc,'shape',None)} scale={getattr(desc,'scale',None)}", flush=True)
        # layer params for w13/w2
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            p = getattr(re, name, None)
            if p is not None:
                print(f"  {name}: shape={list(p.shape)} dtype={p.dtype}", flush=True)
        # exl3 substrate
        for name in ("w13_suh", "w2_suh"):
            p = getattr(re, name, None)
            if p is not None:
                print(f"  {name}: shape={list(p.shape)} dtype={p.dtype}", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
