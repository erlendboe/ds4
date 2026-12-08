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
qm = ffn.experts.routed_experts.quant_method
print("mxfp4_backend:", getattr(qm, "mxfp4_backend", None))
print("moe_kernel:", type(qm.moe_kernel).__name__ if qm.moe_kernel else None)
mk = qm.moe_kernel
if mk is not None:
    for n in dir(mk):
        if not n.startswith("_"):
            try:
                a = getattr(mk, n)
                if isinstance(a, torch.Tensor):
                    print(f"  kernel.{n}: shape={tuple(a.shape)} dtype={a.dtype}")
                elif hasattr(a, "shape"):
                    print(f"  kernel.{n}: type={type(a).__name__}")
            except Exception:
                pass
    fe = getattr(mk, "fused_experts", None)
    if fe is not None:
        print("fused_experts:", type(fe).__name__)
        for n in dir(fe):
            if not n.startswith("_"):
                try:
                    a = getattr(fe, n)
                    if isinstance(a, torch.Tensor):
                        print(f"  fe.{n}: shape={tuple(a.shape)} dtype={a.dtype}")
                except Exception:
                    pass
# Also print the layer w13/w2 attrs again
re = ffn.experts.routed_experts
for n in ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"]:
    if hasattr(re, n):
        t = getattr(re, n)
        print(f"  layer.{n}: shape={tuple(t.shape)} dtype={t.dtype}")
print("=== DONE ===")
