import os
os.environ.setdefault("VLLM_EXL3_MODEL_DIR", "/models/dsv4-vision/tp1")
os.environ.setdefault("VLLM_EXL3_TOTAL_LAYERS", "43")
os.environ.setdefault("VLLM_EXL3_PREFETCH", "off")
os.environ.setdefault("VLLM_EXL3_MADV_AFTER_H2D", "1")
os.environ.setdefault("VLLM_EXL3_TRELLIS_ARENA", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "3600")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29500")

from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.model_loader import get_model
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.config import set_current_vllm_config

args = EngineArgs(
    model="/models/dsv4-vision/tp1", tokenizer="/models/dsv4-vision/tp1",
    trust_remote_code=True, tokenizer_mode="deepseek_v4",
    load_format="instanttensor", quantization="exl3", dtype="bfloat16",
    kv_cache_dtype="fp8_ds_mla", attention_backend="B12X",
    max_model_len=64, block_size=256, gpu_memory_utilization=0.05,
    max_num_seqs=1, max_num_batched_tokens=64,
    enable_prefix_caching=False, enable_chunked_prefill=True,
    skip_mm_profiling=True, limit_mm_per_prompt={"image": 0},
    moe_backend="b12x", linear_backend="b12x",
)
cfg = args.create_engine_config()
init_distributed_environment(world_size=1, rank=0, distributed_init_method="env://", local_rank=0, backend="nccl")
with set_current_vllm_config(cfg):
    initialize_model_parallel(1, 1, 1)
    m = get_model(vllm_config=cfg)

layer = m.language_model.model.layers[0]
print("layer children:", [c for c in layer._modules.keys()])
attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
print("attn class:", type(attn).__name__)
wo_a = attn.wo_a
print("wo_a.weight shape:", tuple(wo_a.weight.shape), "dtype:", wo_a.weight.dtype)
ws = getattr(wo_a, "weight_scale_inv", None)
if ws is None:
    ws = getattr(wo_a, "weight_scale", None)
print("wo_a scale attr:", "weight_scale_inv" if hasattr(wo_a, "weight_scale_inv") else "weight_scale")
print("wo_a scale shape:", tuple(ws.shape) if ws is not None else None, "dtype:", ws.dtype if ws is not None else None)
print("wo_a scale values (first 8):", ws.flatten()[:8].tolist() if ws is not None else None)
print("n_local_groups:", getattr(attn, "n_local_groups", None))
print("o_lora_rank:", getattr(attn, "o_lora_rank", None))
print("einsum_recipe:", getattr(attn, "_einsum_recipe", None))
print("tma_aligned_scales:", getattr(attn, "_tma_aligned_scales", None))
print("DONE")
