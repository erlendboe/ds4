#!/usr/bin/env python3
import sys
from pathlib import Path

def replace(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text()
    if new in text:
        print(f"[skip] {label}")
        return
    n = text.count(old)
    if n != 1:
        print(f"[MISS] {label}: anchor count {n} != 1 in {path}", file=sys.stderr)
        sys.exit(1)
    path.write_text(text.replace(old, new, 1))
    print(f"[patch] {label}")

root = Path(sys.argv[1])
attn = root / "models/deepseek_v4/attention.py"
fi = root / "models/deepseek_v4/nvidia/flashinfer_sparse.py"

replace(attn,
'''        if not kv_cache_dtype.startswith("fp8"):
            raise ValueError(
                "DeepseekV4 fp8_ds_mla layout only supports fp8 "
                f"kv-cache, got {kv_cache_dtype}. Please set "
                "`--kv-cache-dtype fp8` or select a backend that supports "
                "bfloat16 KV cache."
            )
        if kv_cache_dtype != "fp8_ds_mla":
''',
'''        if not (kv_cache_dtype.startswith("fp8") or kv_cache_dtype == "nvfp4_ds_mla"):
            raise ValueError(
                "DeepseekV4 fp8_ds_mla layout only supports fp8 or nvfp4_ds_mla "
                f"kv-cache, got {kv_cache_dtype}. Please set "
                "`--kv-cache-dtype fp8` or select a backend that supports "
                "bfloat16 KV cache."
            )
        if kv_cache_dtype == "nvfp4_ds_mla":
            if cache_config is not None:
                cache_config.cache_dtype = "nvfp4_ds_mla"
            logger.info_once("Using DeepSeek's 352-byte NVFP4 MLA KV cache format.")
            return "nvfp4_ds_mla", torch.uint8
        if kv_cache_dtype != "fp8_ds_mla":
''', "attention dtype resolver")

replace(attn,
'''        uses_fp8_ds_mla_layout = self.kv_cache_dtype == "fp8_ds_mla"
        spec = MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            dtype=torch.uint8 if uses_fp8_ds_mla_layout else self.kv_cache_torch_dtype,
            tokens_per_state=self.compress_ratio,
            cache_dtype_str=self.kv_cache_dtype,
            alignment=576 if uses_fp8_ds_mla_layout else 512,
            model_version="deepseek_v4",
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
''',
'''        uses_fp8_ds_mla_layout = self.kv_cache_dtype == "fp8_ds_mla"
        uses_nvfp4_ds_mla_layout = self.kv_cache_dtype == "nvfp4_ds_mla"
        spec = MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            dtype=torch.uint8 if (uses_fp8_ds_mla_layout or uses_nvfp4_ds_mla_layout) else self.kv_cache_torch_dtype,
            tokens_per_state=self.compress_ratio,
            cache_dtype_str=self.kv_cache_dtype,
            alignment=352 if uses_nvfp4_ds_mla_layout else 576 if uses_fp8_ds_mla_layout else 512,
            model_version="deepseek_v4",
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
''', "attention kv spec")

replace(attn,
'''            state_content_bytes=584 if uses_fp8_ds_mla_layout else None,
''',
'''            state_content_bytes=352 if uses_nvfp4_ds_mla_layout else 584 if uses_fp8_ds_mla_layout else None,
''', "attention state bytes")

replace(fi,
'''        "fp8_ds_mla",
''',
'''        "fp8_ds_mla",
        "nvfp4_ds_mla",
''', "flashinfer supported dtypes list")

replace(fi,
'''            if kv_cache_dtype not in ("fp8", "fp8_e4m3", "fp8_ds_mla"):
''',
'''            if kv_cache_dtype not in ("fp8", "fp8_e4m3", "fp8_ds_mla", "nvfp4_ds_mla"):
''', "flashinfer dtype validation")
