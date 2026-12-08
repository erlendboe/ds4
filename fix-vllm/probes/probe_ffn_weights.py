"""Dump the draft MoE ffn expert weight names/shapes/dtypes."""
import os
import torch

os.environ["VLLM_EXL3_MODEL_DIR"] = "/models/tp1"
os.environ["VLLM_EXL3_TOTAL_LAYERS"] = "43"
os.environ["VLLM_EXL3_PREFETCH"] = "off"
os.environ["VLLM_EXL3_MADV_AFTER_H2D"] = "1"
os.environ["VLLM_EXL3_TRELLIS_ARENA"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_ENGINE_READY_TIMEOUT_S"] = "3600"

from vllm import LLM  # noqa: E402

llm = LLM(
    model="/models/tp1",
    tokenizer="/models/tp1",
    spec_model="/models/dspark-draft-distilled-r2",
    spec_tokens=1,
    gpu_memory_utilization=0.9,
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
ffn = spec.model.layers[0].ffn
print("ffn type:", type(ffn).__name__)
print("=== FFN named_parameters ===")
for name, p in ffn.named_parameters():
    print(f"  {name}: shape={tuple(p.shape)} dtype={p.dtype} requires_grad={p.requires_grad}")

print("=== experts children ===")
ex = ffn.experts
print("experts type:", type(ex).__name__)
for name, mod in ex.named_children():
    print(f"  child: {name} -> {type(mod).__name__}")
    if hasattr(mod, "weight"):
        w = mod.weight
        print(f"    weight: shape={tuple(w.shape)} dtype={w.dtype}")

print("=== routed_experts ===")
re = getattr(ex, "routed_experts", None)
if re is not None:
    print("routed_experts type:", type(re).__name__)
    for name, mod in re.named_children():
        print(f"  child: {name} -> {type(mod).__name__}")
        if hasattr(mod, "weight"):
            w = mod.weight
            print(f"    weight: shape={tuple(w.shape)} dtype={w.dtype}")

print("=== shared_experts ===")
se = ffn.shared_experts
if se is not None:
    print("shared_experts type:", type(se).__name__)
    for name, p in se.named_parameters():
        print(f"  {name}: shape={tuple(p.shape)} dtype={p.dtype}")

print("=== gate ===")
g = ffn.gate
print("gate type:", type(g).__name__)
for name, p in g.named_parameters():
    print(f"  {name}: shape={tuple(p.shape)} dtype={p.dtype}")

print("=== DONE ===")
