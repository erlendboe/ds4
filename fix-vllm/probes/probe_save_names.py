#!/usr/bin/env python3
"""Definitive probe: inspect model.named_parameters() prefix and the FULL _save_draft output.

Run INSIDE the vllm-servetest container.
"""
from __future__ import annotations

import os
import json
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
    # What does the INNER model's named_parameters() actually return?
    all_names = [n for n, _ in model.named_parameters()]
    print(f"INNER model.named_parameters() total={len(all_names)}", flush=True)
    print(f"  first 12: {all_names[:12]}", flush=True)
    layer_names = [n for n in all_names if n.startswith("model.layers.")]
    nonlayer = [n for n in all_names if not n.startswith("model.layers.")]
    print(f"  starts_with_model.layers: {len(layer_names)}", flush=True)
    print(f"  not_model.layers: {len(nonlayer)} first10={nonlayer[:10]}", flush=True)

    # Simulate the _save_draft second loop to see what keys it would produce.
    layers = list(model.layers)
    sim = {}
    for name, p in model.named_parameters():
        if name.startswith("model.layers."):
            continue
        rest = name[len("model."):]
        sim[f"mtp.{len(layers)-1}.{rest}"] = p
    print(f"SECOND-LOOP SIM produced {len(sim)} keys", flush=True)
    print(f"  first 12: {list(sim.keys())[:12]}", flush=True)

    # Now run the real _save_draft to a temp dir and dump the keys.
    import tempfile
    tmp = tempfile.mkdtemp(prefix="ds4-saveprobe-")
    T._save_draft(draft_model, tmp, None)
    print(f"REAL _save_draft -> {tmp}", flush=True)
    idx = json.load(open(tmp + "/model.safetensors.index.json"))
    keys = list(idx["weight_map"].keys())
    print(f"REAL _save_draft total keys={len(keys)}", flush=True)
    print(f"  first 15: {keys[:15]}", flush=True)
    m2 = [k for k in keys if k.startswith("mtp.2")]
    print(f"  mtp.2 keys count={len(m2)}", flush=True)
    print(f"  mtp.2 first 8: {m2[:8]}", flush=True)
    # Check for corrupted keys
    bad = [k for k in keys if ".." in k or ".d_fn" in k or ".roj." in k]
    print(f"  corrupted-looking keys count={len(bad)}", flush=True)
    print(f"  corrupted first 12: {bad[:12]}", flush=True)
    # Dump full keys + decoder layer names + shapes for analysis.
    with open("/ds4/fix-vllm/results/saveprobe_keys.txt", "w") as f:
        for k in sorted(keys):
            f.write(k + "\n")
    with open("/ds4/fix-vllm/results/saveprobe_layers.txt", "w") as f:
        for i, layer in enumerate(list(model.layers)):
            names = [n for n, _ in layer.named_parameters()]
            f.write(f"layer[{i}] count={len(names)}\n")
            for n in names:
                p = dict(layer.named_parameters())[n]
                f.write(f"  {n} shape={list(p.shape)}\n")
    print("DUMPED", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
