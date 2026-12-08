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
from vllm.forward_context import set_forward_context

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

lm = m.get_language_model() if hasattr(m, "get_language_model") else m
inner = lm.model

# Minimal forward-context: a fake attn_metadata so the attention forward
# doesn't crash. The training builds this via GPUModelRunner; here we just
# run the text decoder layers directly with a tiny metadata.
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.config import get_layers_from_vllm_config

attn_layers = get_layers_from_vllm_config(cfg, AttentionLayerBase)
attn_meta = {}
for layer_name, layer in attn_layers.items():
    if hasattr(layer, "prefix"):
        attn_meta[layer.prefix] = None
    else:
        attn_meta[layer_name] = None

ids = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long, device="cuda")
positions = torch.arange(5, dtype=torch.long, device="cuda")

with set_forward_context(attn_meta, cfg, num_tokens=5, slot_mapping=None):
    hidden, aux = inner(ids, positions, None, None)

print("hidden:", tuple(hidden.shape), hidden.dtype)
print("aux:", tuple(aux.shape) if aux is not None else None)
print("DONE")
