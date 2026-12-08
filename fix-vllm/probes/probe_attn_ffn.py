"""Dump the draft model's attention and ffn module structure + config.

Run inside the container with:
  python /ds4/fix-vllm/probes/probe_attn_ffn.py
"""
import os
import torch

os.environ["VLLM_EXL3_MODEL_DIR"] = "/models/tp1"
os.environ["VLLM_EXL3_TOTAL_LAYERS"] = "43"
os.environ["VLLM_EXL3_PREFETCH"] = "off"
os.environ["VLLM_EXL3_MADV_AFTER_H2D"] = "1"
os.environ["VLLM_EXL3_TRELLIS_ARENA"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_ENGINE_READY_TIMEOUT_S"] = "3600"

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.config import ModelConfig  # noqa: E402

llm = LLM(
    model="/models/tp1",
    tokenizer="/models/tp1",
    spec_model="/models/dspark-draft-distilled-r2",
    spec_tokens=1,
    gpu_memory_utilization=0.925,
    moe_backend="b12x",
    linear_backend="b12x",
    load_format="instanttensor",
    attention_backend="B12X",
    kv_cache_dtype="fp8_ds_mla",
    limit_mm_per_prompt={"image": 0},
    enforce_eager=True,
    max_model_len=64,
    skip_mm_profiling=True,
)

spec = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.speculator.model
print("=== CONFIG ===")
cfg = spec.config
for k in [
    "hidden_size", "num_hidden_layers", "num_attention_heads", "head_dim",
    "q_lora_rank", "o_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim",
    "kv_lora_rank", "o_groups", "moe_intermediate_size", "n_routed_experts",
    "num_experts_per_tok", "n_shared_experts", "sliding_window",
    "rms_norm_eps", "hc_mult", "hc_eps", "hc_post_alpha", "hc_sinkhorn_iters",
    "vocab_size", "max_position_embeddings", "rope_theta", "rope_scaling",
    "compress_ratios", "vision_n_layers", "vision_max_n_token",
]:
    print(f"  {k}: {getattr(cfg, k, None)}")

print("=== MODEL ===")
model = spec.model
print("model type:", type(model).__name__)
for name, mod in model.named_children():
    print(f"  child: {name} -> {type(mod).__name__}")

print("=== LAYER 0 ===")
layer = model.layers[0]
print("layer type:", type(layer).__name__)
for name, mod in layer.named_children():
    print(f"  child: {name} -> {type(mod).__name__}")

print("=== ATTN ===")
attn = layer.attn
print("attn type:", type(attn).__name__)
for name, mod in attn.named_children():
    print(f"  child: {name} -> {type(mod).__name__}")
    if hasattr(mod, "weight"):
        w = mod.weight
        print(f"    weight: shape={tuple(w.shape)} dtype={w.dtype} requires_grad={w.requires_grad}")
        for attr in ["weight_scale", "weight_scale_inv", "scale"]:
            if hasattr(mod, attr):
                s = getattr(mod, attr)
                print(f"    {attr}: shape={tuple(s.shape)} dtype={s.dtype}")
        if hasattr(mod, "bias") and mod.bias is not None:
            print(f"    bias: shape={tuple(mod.bias.shape)} dtype={mod.bias.dtype}")

print("=== FFN ===")
ffn = layer.ffn
print("ffn type:", type(ffn).__name__)
for name, mod in ffn.named_children():
    print(f"  child: {name} -> {type(mod).__name__}")
    if hasattr(mod, "weight"):
        w = mod.weight
        print(f"    weight: shape={tuple(w.shape)} dtype={w.dtype} requires_grad={w.requires_grad}")
        for attr in ["weight_scale", "weight_scale_inv", "scale"]:
            if hasattr(mod, attr):
                s = getattr(mod, attr)
                print(f"    {attr}: shape={tuple(s.shape)} dtype={s.dtype}")

print("=== NORMS (layer0) ===")
for name in ["attn_norm", "ffn_norm", "hc_attn_fn", "hc_ffn_fn", "hc_attn_scale", "hc_ffn_scale", "hc_attn_base", "hc_ffn_base"]:
    mod = getattr(layer, name, None)
    if mod is not None:
        if hasattr(mod, "weight"):
            print(f"  {name}: weight shape={tuple(mod.weight.shape)} dtype={mod.weight.dtype} requires_grad={mod.weight.requires_grad}")
        else:
            print(f"  {name}: type={type(mod).__name__} shape={tuple(mod.shape)} dtype={mod.dtype}")

print("=== DONE ===")
