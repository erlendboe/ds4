import os
import sys
import time
import threading
import torch

os.environ.setdefault("VLLM_EXL3_MODEL_DIR", "/models/tp1")
os.environ.setdefault("VLLM_EXL3_TOTAL_LAYERS", "43")
os.environ.setdefault("VLLM_EXL3_PREFETCH", "off")
os.environ.setdefault("VLLM_EXL3_MADV_AFTER_H2D", "1")
os.environ.setdefault("VLLM_EXL3_TRELLIS_ARENA", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "3600")

from vllm import LLM
from vllm.sampling_params import SamplingParams


def test(ckpt_dir, tag):
    llm = LLM(
        model="/models/tp1",
        tokenizer="/models/tp1",
        spec_model=ckpt_dir,
        spec_tokens=1,
        enforce_eager=True,
        max_model_len=64,
        load_format="instanttensor",
        quantization="exl3",
        dtype="bfloat16",
        kv_cache_dtype="fp8_ds_mla",
        attention_backend="B12X",
        moe_backend="b12x",
        linear_backend="b12x",
        gpu_memory_utilization=0.925,
        skip_mm_profiling=True,
        limit_mm_per_prompt={"image": 0},
    )
    print("LLM created", flush=True)
    prompts = ["The capital of France is", "2 + 2 ="]
    sp = SamplingParams(temperature=0.0, max_tokens=16)
    for p in prompts:
        t0 = time.time()
        out = llm.generate([p], sp)
        for r in out:
            print(f"[{tag}] prompt={p!r} out={r.outputs[0].text!r} ({time.time()-t0:.1f}s)", flush=True)
    print(f"[{tag}] DONE", flush=True)


def memmon():
    while True:
        try:
            free = torch.cuda.mem_get_info()[0] / 2**30
            total = torch.cuda.mem_get_info()[1] / 2**30
            with open("/ds4/fix-vllm/logs/memmon.log", "a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} cuda_free={free:.1f}G cuda_total={total:.1f}G\n")
        except Exception:
            pass
        time.sleep(5)


def main():
    ckpt_dir = sys.argv[1] if len(sys.argv) > 1 else "/models/dsv4-vision/dspark-draft-distilled-r2"
    tag = sys.argv[2] if len(sys.argv) > 2 else "r2"
    threading.Thread(target=memmon, daemon=True).start()
    test(ckpt_dir, tag)


if __name__ == "__main__":
    main()
