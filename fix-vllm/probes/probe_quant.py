import os
import torch

os.environ["VLLM_EXL3_MODEL_DIR"] = "/models/tp1"
os.environ["VLLM_EXL3_TOTAL_LAYERS"] = "43"
os.environ["VLLM_EXL3_PREFETCH"] = "off"
os.environ["VLLM_EXL3_MADV_AFTER_H2D"] = "1"
os.environ["VLLM_EXL3_TRELLIS_ARENA"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_ENGINE_READY_TIMEOUT_S"] = "3600"

from vllm import LLM

llm = LLM(
    model="/models/tp1", tokenizer="/models/tp1",
    spec_model="/models/dspark-draft-distilled-r2", spec_tokens=1,
    gpu_memory_utilization=0.9, moe_backend="b12x", linear_backend="b12x",
    load_format="instanttensor", attention_backend="B12X",
    kv_cache_dtype="fp8_ds_mla", limit_mm_per_prompt={"image": 0},
    enforce_eager=True, max_model_len=64, skip_mm_profiling=True,
)

spec = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.speculator.model
ffn = spec.model.layers[0].ffn
re = ffn.experts.routed_experts
print("quant_method:", type(re.quant_method).__name__)
qm = re.quant_method
for n in ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale", "w13_weight_scale_inv", "w2_weight_scale_inv"]:
    if hasattr(re, n):
        t = getattr(re, n)
        print(n, "shape=", tuple(t.shape), "dtype=", t.dtype, "requires_grad=", t.requires_grad)
print("=== quant_method attrs ===")
for n in dir(qm):
    if not n.startswith("_"):
        print(n)
print("=== DONE ===")
