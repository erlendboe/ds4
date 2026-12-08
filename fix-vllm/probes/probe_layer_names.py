import os, sys
os.environ.setdefault("VLLM_EXL3_MODEL_DIR", "/models/tp1")
os.environ.setdefault("VLLM_EXL3_TOTAL_LAYERS", "43")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("INSTANTTENSOR_BACKEND", "BUFFERED")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "12345")
os.environ.setdefault("VLLM_TARGET_DEVICE", "cuda")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "drafter-training", "scripts"))
try:
    import train_dspark_draft as T
except ImportError:
    print("probe needs ../drafter-training/scripts (not in this repo)", file=sys.stderr)
    sys.exit(1)
from vllm.engine.arg_utils import EngineArgs
from vllm.config import set_current_vllm_config

# Force the platform to CUDA even though NVML is unavailable (CPU-only container).
import vllm.platforms as _p
from vllm.platforms.cuda import CudaPlatform
_p.current_platform = CudaPlatform()

draft = "/models/dsv4-vision/dspark-draft-distilled-r2"
target = "/models/dsv4-vision/tp1"
spec = {
    "method": "dspark",
    "model": draft,
    "num_speculative_tokens": 5,
    "draft_sample_method": "probabilistic",
    "rejection_sample_method": "standard",
    "attention_backend": "B12X",
    "enable_adaptive_verification": True,
}
args = EngineArgs(
    model=target, tokenizer=target, trust_remote_code=True,
    tokenizer_mode="deepseek_v4", load_format="instanttensor",
    quantization="exl3", dtype="bfloat16", kv_cache_dtype="fp8_ds_mla",
    max_model_len=32, block_size=256, gpu_memory_utilization=0.925,
    max_num_seqs=1, max_num_batched_tokens=32,
    max_cudagraph_capture_size=6, cudagraph_capture_sizes=[6],
    enable_prefix_caching=False,
    enable_chunked_prefill=True, skip_mm_profiling=True,
    limit_mm_per_prompt={"image": 0},
    attention_backend="B12X",
    speculative_config=spec,
    compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE", "custom_ops": ["all"]},
    served_model_name="deepseek-v4-flash-vision-exp",
    reasoning_parser="deepseek_v4",
    kv_cache_memory_bytes=0,
)
cfg = args.create_engine_config()
T._configure_draft_layers(cfg, 3)
T._patch_dspark_no_transient_heads()
print("cfg built", flush=True)

from vllm.models.deepseek_v4.nvidia.dspark import DSparkDeepseekV4Model
from vllm.distributed import init_distributed_environment, initialize_model_parallel
with set_current_vllm_config(cfg):
    init_distributed_environment(world_size=1, rank=0, distributed_init_method="env://", local_rank=0, backend="nccl")
    initialize_model_parallel(1, 1, 1)
    model = DSparkDeepseekV4Model(vllm_config=cfg, prefix="model")
print("model built", flush=True)
layers = list(model.layers)
print(f"num layers={len(layers)}", flush=True)
for i, layer in enumerate(layers):
    names = [n for n, _ in layer.named_parameters()]
    print(f"  layer[{i}] prefix params count={len(names)}", flush=True)
    ffn_names = [n for n in names if n.startswith("ffn.")]
    print(f"    ffn names count={len(ffn_names)}", flush=True)
    # print all ffn names (first 20)
    print(f"    ffn first 20: {ffn_names[:20]}", flush=True)
    # print shapes of the w13/w2 tensors
    for n in names:
        if "w13" in n or n == "ffn.gate.weight":
            p = dict(layer.named_parameters())[n]
            print(f"    {n} shape={list(p.shape)}", flush=True)
print("DONE", flush=True)
