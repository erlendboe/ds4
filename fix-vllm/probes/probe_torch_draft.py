#!/usr/bin/env python3
"""Compare the torch draft forward vs the kernel draft forward + grad flow.

Run INSIDE the vllm-servetest container.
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
from torch_draft import draft_forward_torch


def rg(t, label):
    print(f"[TRACE] {label}: shape={tuple(t.shape)} requires_grad={t.requires_grad} grad_fn={type(t.grad_fn).__name__ if t.grad_fn else None}", flush=True)
    return t


def main():
    target = "/models/tp1"
    draft = "/models/dspark-draft-distilled-r2"
    max_len = 32
    kv_mem = 0
    draft_layers = 3

    target_model, draft_model, tokenizer, inner, cfg = T.load_models(
        target, draft, max_len, kv_mem, draft_layers, skip_draft=False, gpu_mem=0.9
    )
    print("models loaded", flush=True)

    fctx = T.setup_forward_context(target_model, draft_model, cfg, max_len)
    print("fctx ready", flush=True)

    ids = [1, 2, 3, 4, 5, 6, 7]
    ids_t = torch.tensor(ids, dtype=torch.long, device="cuda")
    positions = torch.arange(len(ids), dtype=torch.long, device="cuda")
    n = len(ids)
    attn_metadata = T.build_attn_metadata(fctx["runner"], n, fctx["bs"])

    from vllm.forward_context import set_forward_context

    with torch.no_grad():
        with set_forward_context(attn_metadata, fctx["cfg"], num_tokens=n, slot_mapping=attn_metadata):
            hidden, aux = inner(ids_t, positions, None, None)
        target_logits = target_model.get_language_model().compute_logits(hidden)

    main_x = draft_model.combine_hidden_states(torch.cat(aux, dim=-1))

    swa_meta = attn_metadata["language_model.model.layers.0.attn.swa_cache"]
    slot = getattr(swa_meta, "slot_mapping", None)
    draft_model.precompute_and_store_context_kv(
        main_x, positions, [slot] * draft_model.model.num_dspark_layers
    )

    # Kernel forward
    with set_forward_context(attn_metadata, fctx["cfg"], num_tokens=n, slot_mapping=attn_metadata):
        kernel_hidden = draft_model(ids_t, positions, inputs_embeds=main_x)
    print(f"[KERNEL] kernel_hidden shape={tuple(kernel_hidden.shape)} requires_grad={kernel_hidden.requires_grad}", flush=True)

    # Torch forward
    torch_hidden = draft_forward_torch(draft_model, ids_t, main_x, positions)
    print(f"[TORCH] torch_hidden shape={tuple(torch_hidden.shape)} requires_grad={torch_hidden.requires_grad}", flush=True)

    # Compare
    diff = (kernel_hidden.to(torch.float32) - torch_hidden.to(torch.float32)).abs()
    print(f"[CMP] max_abs_diff={diff.max().item():.6f} mean_abs_diff={diff.mean().item():.6f}", flush=True)

    # Grad flow through torch forward
    kernel_logits = draft_model.compute_logits(kernel_hidden.detach())
    torch_logits = draft_model.compute_logits(torch_hidden)
    loss = torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(torch_logits, dim=-1),
        torch.nn.functional.softmax(kernel_logits, dim=-1),
        reduction="batchmean",
    )
    rg(loss, "loss")
    loss.backward()
    for n, p in draft_model.named_parameters():
        if p.requires_grad:
            status = "None" if p.grad is None else f"OK({p.grad.abs().max().item():.4f})"
            print(f"[GRAD] {n}: {status}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
