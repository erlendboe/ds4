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

import torch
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
)
cfg = args.create_engine_config()
init_distributed_environment(world_size=1, rank=0, distributed_init_method="env://", local_rank=0, backend="nccl")
with set_current_vllm_config(cfg):
    initialize_model_parallel(1, 1, 1)
    m = get_model(vllm_config=cfg)

layer = m.language_model.model.layers[0]
attn = layer.attn
wo_a = attn.wo_a
print("attn class:", type(attn).__name__)
print("wo_a.weight:", tuple(wo_a.weight.shape), wo_a.weight.dtype)
ws = getattr(wo_a, "weight_scale_inv", None)
if ws is None:
    ws = getattr(wo_a, "weight_scale", None)
print("wo_a scale:", tuple(ws.shape), ws.dtype)
print("n_local_groups:", attn.n_local_groups, "o_lora_rank:", attn.o_lora_rank)
print("einsum_recipe:", attn._einsum_recipe, "tma:", attn._tma_aligned_scales)

# Directly call deep_gemm_fp8_o_proj with a dummy input matching the actual
# attention output shape [T, G, D].
from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj

T = 5
G = attn.n_local_groups
heads_per_group = attn.n_local_heads // G
head_dim = attn.nope_head_dim + attn.rope_head_dim
num_heads = G * heads_per_group
print("heads_per_group:", heads_per_group, "num_heads:", num_heads, "head_dim:", head_dim)
o = torch.randn(T, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
positions = torch.arange(T, device="cuda", dtype=torch.long)
cos_sin_cache = attn.rotary_emb.cos_sin_cache
print("cos_sin_cache:", tuple(cos_sin_cache.shape), cos_sin_cache.dtype)
z = deep_gemm_fp8_o_proj(
    o, positions, cos_sin_cache, wo_a, wo_b=lambda x: x,
    n_groups=G, heads_per_group=attn.n_local_heads // G,
    nope_dim=attn.nope_head_dim, rope_dim=attn.rope_head_dim,
    o_lora_rank=attn.o_lora_rank,
    einsum_recipe=attn._einsum_recipe, tma_aligned_scales=attn._tma_aligned_scales,
)
print("o_proj output:", tuple(z.shape), z.dtype)
print("DONE")
