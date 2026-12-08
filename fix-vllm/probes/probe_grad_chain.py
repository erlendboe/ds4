#!/usr/bin/env python3
"""Trace requires_grad through the DSpark draft forward to find where grad is lost.

Run INSIDE the vllm-servetest container.  Loads target + draft, sets up the
forward context, then runs the draft forward stage-by-stage printing
requires_grad at each step so we know exactly which custom ops to wrap in an
autograd.Function.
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

def rg(t, label):
    print(f"[TRACE] {label}: shape={tuple(t.shape)} requires_grad={t.requires_grad} grad_fn={type(t.grad_fn).__name__ if t.grad_fn else None}", flush=True)
    return t

def main():
    target = "/models/tp1"
    draft = "/models/dspark-draft-distilled-r2"
    max_len = 32
    kv_mem = 0
    draft_layers = 3
    cfg = None

    target_model, draft_model, tokenizer, inner, cfg = T.load_models(
        target, draft, max_len, kv_mem, draft_layers, skip_draft=False
    )
    print("models loaded", flush=True)

    fctx = T.setup_forward_context(target_model, draft_model, cfg, max_len)
    print("fctx ready", flush=True)

    # single chunk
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
    rg(main_x, "main_x")

    swa_meta = attn_metadata["language_model.model.layers.0.attn.swa_cache"]
    slot = getattr(swa_meta, "slot_mapping", None)
    draft_model.precompute_and_store_context_kv(
        main_x, positions, [slot] * draft_model.model.num_dspark_layers
    )

    model = draft_model.model
    print(f"hc_mult={model.hc_mult} hc_head_fn={type(model.hc_head_fn).__name__} main_norm={type(model.norm).__name__}", flush=True)

    # Replicate model.forward step by step
    with set_forward_context(attn_metadata, fctx["cfg"], num_tokens=n, slot_mapping=attn_metadata):
        hidden_states = main_x.unsqueeze(-2).repeat(1, model.hc_mult, 1)
        rg(hidden_states, "hidden_states(expanded)")
        residual = post_mix = res_mix = None
        for i, layer in enumerate(model.layers):
            hidden_states, residual, post_mix, res_mix = layer(
                hidden_states, positions, ids_t, post_mix, res_mix, residual,
                mega_gate_metadata=None,
            )
            rg(hidden_states, f"layer{i} out")
            rg(residual, f"layer{i} residual")
        from vllm.models.deepseek_v4.nvidia.dspark import mhc_post_tilelang, hc_head_fused_kernel_tilelang
        hidden_states = mhc_post_tilelang(hidden_states, residual, post_mix, res_mix)
        rg(hidden_states, "mhc_post out")
        hidden_states = hc_head_fused_kernel_tilelang(
            hidden_states, model.hc_head_fn, model.hc_head_scale, model.hc_head_base,
            model.rms_norm_eps, model.hc_eps,
        )
        rg(hidden_states, "hc_head out")

    draft_logits = draft_model.compute_logits(hidden_states)
    rg(draft_logits, "draft_logits")

    # loss + backward
    loss = torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(draft_logits, dim=-1),
        torch.nn.functional.softmax(target_logits, dim=-1),
        reduction="batchmean",
    )
    rg(loss, "loss")
    loss.backward()
    trainable = [p for n, p in draft_model.named_parameters() if n.startswith("model.")]
    for n, p in draft_model.named_parameters():
        if p.requires_grad:
            print(f"[TRACE] param {n}: grad={'None' if p.grad is None else 'OK'}", flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
