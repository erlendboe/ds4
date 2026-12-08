#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Enable the true-432 nvfp4_ds_mla MLA cache path in the B12X stack.

Source: the GaelicThunder recipe's DSV4-One-DGX-Spark overlay
(../DeepSeek-V4-Flash-Vision-One-DGX-Spark/overlay/dsvision). The clean
vllm-node-b12x base only supports fp8_ds_mla; the production step6c image
carries this untracked patch set that adds nvfp4_ds_mla support to
attention.py, sparse_swa.py, b12x.py and compressor.py. This mod reproduces
that patch set so the reproducible build matches the production image.

Idempotent: every replacement is skipped if its new text is already present.
"""
import sys
import pathlib

MARKER = "[fix-dsv4-nvfp4-mla]"


def replace(path: pathlib.Path, old: str, new: str, label: str) -> None:
    text = path.read_text()
    if new in text:
        print(f"  [skip] {label}")
        return
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"[MISS] {label}: anchor count {n} != 1 in {path}")
    path.write_text(text.replace(old, new, 1))
    print(f"  [patch] {label}")


def insert_after(path: pathlib.Path, anchor: str, block: str, label: str) -> None:
    text = path.read_text()
    if block in text:
        print(f"  [skip] {label}")
        return
    n = text.count(anchor)
    if n != 1:
        raise SystemExit(f"[MISS] {label}: anchor count {n} != 1 in {path}")
    path.write_text(text.replace(anchor, anchor + block, 1))
    print(f"  [patch] {label}")


def insert_before(path: pathlib.Path, anchor: str, block: str, label: str) -> None:
    text = path.read_text()
    if block in text:
        print(f"  [skip] {label}")
        return
    n = text.count(anchor)
    if n != 1:
        raise SystemExit(f"[MISS] {label}: anchor count {n} != 1 in {path}")
    path.write_text(text.replace(anchor, block + anchor, 1))
    print(f"  [patch] {label}")


def main() -> None:
    root = pathlib.Path(sys.argv[1])
    attn = root / "models/deepseek_v4/attention.py"
    swa = root / "v1/attention/backends/mla/sparse_swa.py"
    b12x = root / "models/deepseek_v4/nvidia/b12x.py"
    comp = root / "models/deepseek_v4/compressor.py"

    # --- attention.py --------------------------------------------------------
    # 1. import os (the test image may already have it from another mod).
    if "import os\n" not in attn.read_text():
        insert_after(
            attn,
            "import torch\n",
            "import os\n",
            "attention.py: import os",
        )

    # 2. _use_padded_nvfp4_cache helper before the resolve function.
    insert_before(
        attn,
        "def _resolve_dsv4_kv_cache_dtype(\n",
        'def _use_padded_nvfp4_cache() -> bool:\n'
        '    """Use the proven 584-byte FP8 record under the NVFP4 cache control path."""\n'
        '    return os.getenv("VLLM_DSV4_PADDED_NVFP4", "0") == "1"\n'
        "\n\n",
        "attention.py: _use_padded_nvfp4_cache",
    )

    # 3. resolve: allow nvfp4_ds_mla.
    replace(
        attn,
        '        # fp8_ds_mla block format: UE8M0 block-scaled fp8 packed as uint8.\n'
        '        if kv_cache_dtype == "auto":\n'
        '            kv_cache_dtype = "fp8"\n'
        '        if not kv_cache_dtype.startswith("fp8"):\n'
        '            raise ValueError(\n'
        '                "DeepseekV4 fp8_ds_mla layout only supports fp8 "\n'
        '                f"kv-cache, got {kv_cache_dtype}. Please set "\n'
        '                "`--kv-cache-dtype fp8` or select a backend that supports "\n'
        '                "bfloat16 KV cache."\n'
        '            )\n'
        '        if kv_cache_dtype != "fp8_ds_mla":\n',
        '        # Sparse MLA packed formats use byte-addressed per-token records.\n'
        '        if kv_cache_dtype == "auto":\n'
        '            kv_cache_dtype = "fp8"\n'
        '        if not (kv_cache_dtype.startswith("fp8") or kv_cache_dtype == "nvfp4_ds_mla"):\n'
        '            raise ValueError(\n'
        '                "DeepseekV4 packed MLA layout only supports fp8_ds_mla or "\n'
        '                f"nvfp4_ds_mla, got {kv_cache_dtype}. Please set "\n'
        '                "`--kv-cache-dtype fp8` or select a backend that supports "\n'
        '                "bfloat16 KV cache."\n'
        '            )\n'
        '        if kv_cache_dtype == "nvfp4_ds_mla":\n'
        '            if _use_padded_nvfp4_cache():\n'
        '                logger.info_once(\n'
        '                    "Using DeepSeek\'s 584-byte padded FP8 MLA compatibility "\n'
        '                    "record under nvfp4_ds_mla."\n'
        '                )\n'
        '            else:\n'
        '                logger.info_once(\n'
        '                    "Using DeepSeek\'s 432-byte NVFP4 MLA KV cache format."\n'
        '                )\n'
        '            return kv_cache_dtype, torch.uint8\n'
        '        if kv_cache_dtype != "fp8_ds_mla":\n',
        "attention.py: resolve nvfp4 support",
    )

    # 4. __init__ compressor: pass use_fp4_cache for the nvfp4 path.
    replace(
        attn,
        '                prefix=f"{prefix}.compressor",\n'
        '                k_cache_prefix=self.prefix,\n'
        '            )\n',
        '                prefix=f"{prefix}.compressor",\n'
        '                k_cache_prefix=self.prefix,\n'
        '                use_fp4_cache=(\n'
        '                    self.kv_cache_dtype == "nvfp4_ds_mla"\n'
        '                    and not _use_padded_nvfp4_cache()\n'
        '                ),\n'
        '            )\n',
        "attention.py: compressor use_fp4_cache",
    )

    # 5. MLA KV spec: nvfp4 alignment / state bytes.
    replace(
        attn,
        '        uses_fp8_ds_mla_layout = self.kv_cache_dtype == "fp8_ds_mla"\n'
        '        return MLAAttentionSpec(\n'
        '            block_size=vllm_config.cache_config.block_size,\n'
        '            num_kv_heads=1,\n'
        '            head_size=self.head_dim,\n'
        '            dtype=torch.uint8 if uses_fp8_ds_mla_layout else self.kv_cache_torch_dtype,\n'
        '            tokens_per_state=self.compress_ratio,\n'
        '            cache_dtype_str=self.kv_cache_dtype,\n'
        '            alignment=576 if uses_fp8_ds_mla_layout else 512,\n'
        '            model_version="deepseek_v4",\n'
        '            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),\n'
        '            # DeepseekV4: 448B NoPE + 128B RoPE + 8B fp8 scale = 584B per token;\n'
        '            # head_size stays semantic (512).\n'
        '            state_content_bytes=584 if uses_fp8_ds_mla_layout else None,\n'
        '        )\n',
        '        uses_fp8_ds_mla_layout = self.kv_cache_dtype == "fp8_ds_mla"\n'
        '        uses_nvfp4_ds_mla_layout = self.kv_cache_dtype == "nvfp4_ds_mla"\n'
        '        padded_nvfp4 = uses_nvfp4_ds_mla_layout and _use_padded_nvfp4_cache()\n'
        '        return MLAAttentionSpec(\n'
        '            block_size=vllm_config.cache_config.block_size,\n'
        '            num_kv_heads=1,\n'
        '            head_size=self.head_dim,\n'
        '            dtype=torch.uint8 if uses_fp8_ds_mla_layout or uses_nvfp4_ds_mla_layout else self.kv_cache_torch_dtype,\n'
        '            tokens_per_state=self.compress_ratio,\n'
        '            cache_dtype_str=self.kv_cache_dtype,\n'
        '            alignment=(\n'
        '                576\n'
        '                if uses_fp8_ds_mla_layout or padded_nvfp4\n'
        '                else 432\n'
        '                if uses_nvfp4_ds_mla_layout\n'
        '                else 512\n'
        '            ),\n'
        '            model_version="deepseek_v4",\n'
        '            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),\n'
        '            # NVFP4 uses the true 432B/token record (256B E2M1 + 32B E4M3 + 16B\n'
        '            # pad + 128B BF16 RoPE).\n'
        '            state_content_bytes=(\n'
        '                584\n'
        '                if uses_fp8_ds_mla_layout or padded_nvfp4\n'
        '                else 432\n'
        '                if uses_nvfp4_ds_mla_layout\n'
        '                else None\n'
        '            ),\n'
        '        )\n',
        "attention.py: MLA kv spec nvfp4",
    )

    # 6. Indexer cache spec: 132B state, 512B alignment.
    replace(
        attn,
        '        uses_fp8_ds_mla_layout = vllm_config.cache_config.cache_dtype == "fp8_ds_mla"\n'
        '        return MLAAttentionSpec(\n'
        '            block_size=self.cache_config.block_size,\n'
        '            num_kv_heads=1,\n'
        '            head_size=self.head_dim,\n'
        '            dtype=self.dtype,\n'
        '            tokens_per_state=self.compress_ratio,\n'
        '            # 576B for FlashMLA packing; 512B for FlashInfer sparse (#44577).\n'
        '            alignment=576 if uses_fp8_ds_mla_layout else 512,\n'
        '        )\n',
        '        # The B12x indexer stores 128B per-row indexer head + 4B scale = 132B.\n'
        '        return MLAAttentionSpec(\n'
        '            block_size=self.cache_config.block_size,\n'
        '            num_kv_heads=1,\n'
        '            head_size=self.head_dim,\n'
        '            dtype=self.dtype,\n'
        '            tokens_per_state=self.compress_ratio,\n'
        '            alignment=512,\n'
        '            state_content_bytes=132,\n'
        '        )\n',
        "attention.py: indexer spec",
    )

    # --- sparse_swa.py ------------------------------------------------------
    if "import os\n" not in swa.read_text():
        insert_after(
            swa,
            "import torch\n",
            "import os\n",
            "sparse_swa.py: import os",
        )

    insert_before(
        swa,
        "class DeepseekV4SWACache(torch.nn.Module, AttentionLayerBase):\n",
        'def _use_padded_nvfp4_cache() -> bool:\n'
        '    return os.getenv("VLLM_DSV4_PADDED_NVFP4", "0") == "1"\n'
        "\n\n",
        "sparse_swa.py: _use_padded_nvfp4_cache",
    )

    replace(
        swa,
        '        uses_fp8_ds_mla_layout = self.cache_config.cache_dtype == "fp8_ds_mla"\n'
        '        return SlidingWindowMLASpec(\n'
        '            block_size=self.block_size,\n'
        '            num_kv_heads=1,\n'
        '            head_size=self.head_dim,\n'
        '            dtype=self.dtype,\n'
        '            sliding_window=self.window_size,\n'
        '            cache_dtype_str=self.cache_config.cache_dtype,\n'
        '            state_content_bytes=(\n'
        '                self.packed_bytes_per_token if uses_fp8_ds_mla_layout else None\n'
        '            ),\n'
        '            # FlashMLA packing stride; 512B for FlashInfer sparse (#44577).\n'
        '            alignment=self.packed_page_alignment if uses_fp8_ds_mla_layout else 512,\n'
        '            model_version="deepseek_v4",\n'
        '            kv_quant_mode=get_kv_quant_mode(self.cache_config.cache_dtype),\n'
        '        )\n',
        '        uses_fp8_ds_mla_layout = self.cache_config.cache_dtype == "fp8_ds_mla"\n'
        '        uses_nvfp4_ds_mla_layout = self.cache_config.cache_dtype == "nvfp4_ds_mla"\n'
        '        padded_nvfp4 = uses_nvfp4_ds_mla_layout and _use_padded_nvfp4_cache()\n'
        '        return SlidingWindowMLASpec(\n'
        '            block_size=self.block_size,\n'
        '            num_kv_heads=1,\n'
        '            head_size=self.head_dim,\n'
        '            dtype=self.dtype,\n'
        '            sliding_window=self.window_size,\n'
        '            cache_dtype_str=self.cache_config.cache_dtype,\n'
        '            state_content_bytes=(\n'
        '                584\n'
        '                if uses_fp8_ds_mla_layout or padded_nvfp4\n'
        '                else 432\n'
        '                if uses_nvfp4_ds_mla_layout\n'
        '                else None\n'
        '            ),\n'
        '            # FlashMLA packing stride; 512B for FlashInfer sparse.\n'
        '            alignment=(\n'
        '                576\n'
        '                if uses_fp8_ds_mla_layout or padded_nvfp4\n'
        '                else 432\n'
        '                if uses_nvfp4_ds_mla_layout\n'
        '                else 512\n'
        '            ),\n'
        '            model_version="deepseek_v4",\n'
        '            kv_quant_mode=get_kv_quant_mode(self.cache_config.cache_dtype),\n'
        '        )\n',
        "sparse_swa.py: kv spec nvfp4",
    )

    # --- b12x.py -------------------------------------------------------------
    # Ensure the nvfp4 constants + _cdiv are present, then insert the page
    # helper. Handles both the clean base (constants absent) and the case
    # where port-sparkinfer-mla already inserted the constants.
    b12x_text = b12x.read_text()

    const_block = (
        "_DSV4_NVFP4_CACHE_BYTES_PER_TOKEN = 432\n"
        "_DSV4_CACHE_PAD_ALIGNMENT_BYTES = 576\n"
        "def _cdiv(x: int, y: int) -> int:\n"
        "    return (int(x) + int(y) - 1) // int(y)\n"
    )
    if "_DSV4_NVFP4_CACHE_BYTES_PER_TOKEN = 432" not in b12x_text:
        insert_after(
            b12x,
            "_DSV4_CACHE_BYTES_PER_TOKEN = 584\n",
            const_block + "\n",
            "b12x.py: nvfp4 constants",
        )
    elif "def _cdiv(x: int, y: int) -> int:\n" not in b12x_text:
        insert_after(
            b12x,
            "_DSV4_CACHE_PAD_ALIGNMENT_BYTES = 576\n",
            "def _cdiv(x: int, y: int) -> int:\n"
            "    return (int(x) + int(y) - 1) // int(y)\n"
            "\n",
            "b12x.py: _cdiv",
        )

    page_block = (
        'def _dsv4_b12x_page_nbytes(page_size: int, cache_dtype: str) -> int:\n'
        '    if cache_dtype == "nvfp4_ds_mla":\n'
        '        if os.getenv("VLLM_DSV4_PADDED_NVFP4", "0") == "1":\n'
        '            payload_nbytes = int(page_size) * _DSV4_CACHE_BYTES_PER_TOKEN\n'
        '            return (\n'
        '                _cdiv(payload_nbytes, _DSV4_CACHE_PAD_ALIGNMENT_BYTES)\n'
        '                * _DSV4_CACHE_PAD_ALIGNMENT_BYTES\n'
        '            )\n'
        '        return int(page_size) * _DSV4_NVFP4_CACHE_BYTES_PER_TOKEN\n'
        '    payload_nbytes = int(page_size) * _DSV4_CACHE_BYTES_PER_TOKEN\n'
        '    return (\n'
        '        _cdiv(payload_nbytes, _DSV4_CACHE_PAD_ALIGNMENT_BYTES)\n'
        '        * _DSV4_CACHE_PAD_ALIGNMENT_BYTES\n'
        '    )\n'
        "\n"
    )
    if "def _dsv4_b12x_page_nbytes" not in b12x.read_text():
        if "def _cdiv(x: int, y: int) -> int:\n" in b12x.read_text():
            insert_after(
                b12x,
                "def _cdiv(x: int, y: int) -> int:\n"
                "    return (int(x) + int(y) - 1) // int(y)\n",
                "\n" + page_block,
                "b12x.py: _dsv4_b12x_page_nbytes",
            )
        else:
            insert_after(
                b12x,
                "_DSV4_CACHE_BYTES_PER_TOKEN = 584\n",
                "\n" + page_block,
                "b12x.py: _dsv4_b12x_page_nbytes",
            )

    replace(
        b12x,
        '    page_nbytes = int(page_size) * _DSV4_CACHE_BYTES_PER_TOKEN\n'
        '    if page_nbytes <= 0:\n',
        '    page_nbytes = _dsv4_b12x_page_nbytes(page_size, cache_dtype)\n'
        '    if page_nbytes <= 0:\n',
        "b12x.py: page_nbytes",
    )

    # The page_nbytes helper needs the cache dtype; thread it through the
    # _cache_page_view signature and its caller.
    replace(
        b12x,
        'def _cache_page_view(\n'
        '    cache: torch.Tensor,\n'
        '    page_size: int,\n'
        '    name: str,\n'
        ') -> torch.Tensor:\n',
        'def _cache_page_view(\n'
        '    cache: torch.Tensor,\n'
        '    page_size: int,\n'
        '    name: str,\n'
        '    cache_dtype: str = "fp8_ds_mla",\n'
        ') -> torch.Tensor:\n',
        "b12x.py: _cache_page_view cache_dtype",
    )

    replace(
        b12x,
        '            view = _cache_page_view(cache, page_size, name)\n',
        '            view = _cache_page_view(cache, page_size, name, self.kv_cache_dtype)\n',
        "b12x.py: _get_cache_page_view pass dtype",
    )

    replace(
        b12x,
        '    if expected_stride < page_nbytes:\n'
        '        raise RuntimeError(\n'
        '            f"{name} page width {expected_stride} is smaller than its "\n'
        '            f"{page_nbytes}-byte payload"\n'
        '        )\n',
        '    if expected_stride > page_stride:\n'
        '        raise RuntimeError(\n'
        '            f"{name} page width {expected_stride} exceeds its "\n'
        '            f"{page_stride}-byte page stride"\n'
        '        )\n',
        "b12x.py: stride check",
    )

    # --- flashinfer _preparation.py -------------------------------------------
    # The clean base's compressed_sparse_mla preparation only routes
    # deepseek_v41 through the unified traits; deepseek_v4 falls to None and the
    # prepared call never passes scale_format, so a true-432 NVFP4 cache is
    # validated as FP8 (584B/token) and the decode forward rejects it
    # ("page byte width must be the contiguous payload 37376 or padded width
    # 37440 ... got 27648"). Add the nvfp4_dsv4 detection and DSV4 traits /
    # scale_format plumbing so the nvfp4_ds_mla path is prepared correctly.
    flashinfer = root.parent / "flashinfer/experimental/b12x/attention/compressed_sparse_mla/_preparation.py"

    # 1. compile_compressed_sparse_mla: detect nvfp4 and route DSV4 traits.
    replace(
        flashinfer,
        '    traits = (\n'
        '        replace(\n'
        '            make_unified_traits(\n'
        '                ModelType.DSV41,\n'
        '                ComputeMode.FP8\n'
        '                if config.v41_compute_mode == "fp8"\n'
        '                else ComputeMode.BF16,\n'
        '                ScaleFormat.NVFP4_E4M3,\n'
        '                fp8_rope=False,\n'
        '            ),\n'
        '            fp8_internal=config.v41_compute_mode == "fp8",\n'
        '        )\n'
        '        if query.cache_format == "deepseek_v41"\n'
        '        else None\n'
        '    )\n',
        '    nvfp4_dsv4 = (\n'
        '        query.cache_format == "deepseek_v4"\n'
        '        and int(query.swa_cache_shape[1]) == int(query.swa_page_size) * 432\n'
        '    )\n'
        '    traits = (\n'
        '        replace(\n'
        '            make_unified_traits(\n'
        '                ModelType.DSV41,\n'
        '                ComputeMode.FP8\n'
        '                if config.v41_compute_mode == "fp8"\n'
        '                else ComputeMode.BF16,\n'
        '                ScaleFormat.NVFP4_E4M3,\n'
        '                fp8_rope=False,\n'
        '            ),\n'
        '            fp8_internal=config.v41_compute_mode == "fp8",\n'
        '        )\n'
        '        if query.cache_format == "deepseek_v41"\n'
        '        else (\n'
        '            make_unified_traits(\n'
        '                ModelType.DSV4,\n'
        '                ComputeMode.BF16,\n'
        '                ScaleFormat.NVFP4_E4M3,\n'
        '                fp8_rope=False,\n'
        '            )\n'
        '            if nvfp4_dsv4\n'
        '            else None\n'
        '        )\n'
        '    )\n',
        "flashinfer _preparation.py: DSV4 traits (compile)",
    )

    # 2. compile_compressed_sparse_mla_mg: detect nvfp4 and route DSV4 traits.
    replace(
        flashinfer,
        '    traits = (\n'
        '        replace(\n'
        '            make_unified_traits(\n'
        '                ModelType.DSV41,\n'
        '                ComputeMode.BF16,\n'
        '                ScaleFormat.NVFP4_E4M3,\n'
        '                fp8_rope=False,\n'
        '            ),\n'
        '            fp8_internal=config.v41_compute_mode == "fp8",\n'
        '        )\n'
        '        if query.cache_format == "deepseek_v41"\n'
        '        else None\n'
        '    )\n',
        '    nvfp4_dsv4 = (\n'
        '        query.cache_format == "deepseek_v4"\n'
        '        and int(query.swa_cache_shape[1]) == int(query.swa_page_size) * 432\n'
        '    )\n'
        '    traits = (\n'
        '        replace(\n'
        '            make_unified_traits(\n'
        '                ModelType.DSV41,\n'
        '                ComputeMode.BF16,\n'
        '                ScaleFormat.NVFP4_E4M3,\n'
        '                fp8_rope=False,\n'
        '            ),\n'
        '            fp8_internal=config.v41_compute_mode == "fp8",\n'
        '        )\n'
        '        if query.cache_format == "deepseek_v41"\n'
        '        else (\n'
        '            make_unified_traits(\n'
        '                ModelType.DSV4,\n'
        '                ComputeMode.BF16,\n'
        '                ScaleFormat.NVFP4_E4M3,\n'
        '                fp8_rope=False,\n'
        '            )\n'
        '            if nvfp4_dsv4\n'
        '            else None\n'
        '        )\n'
        '    )\n',
        "flashinfer _preparation.py: DSV4 traits (mg)",
    )

    # 3. _PreparedCompressedSparseMla.run: pass scale_format for nvfp4.
    replace(
        flashinfer,
        '        return compressed_sparse_mla_decode_forward(\n'
        '            binding=binding,\n'
        '            prepared=self.launch,\n'
        '            mapper_launcher=self.mapper,\n'
        '            cache_format=self.query.cache_format,\n'
        '            **kwargs,\n'
        '        )\n',
        '        from b12x.attention._shared.mla.traits import ScaleFormat\n'
        '\n'
        '        nvfp4_dsv4 = (\n'
        '            self.query.cache_format == "deepseek_v4"\n'
        '            and int(self.query.swa_cache_shape[1])\n'
        '            == int(self.query.swa_page_size) * 432\n'
        '        )\n'
        '        return compressed_sparse_mla_decode_forward(\n'
        '            binding=binding,\n'
        '            prepared=self.launch,\n'
        '            mapper_launcher=self.mapper,\n'
        '            cache_format=self.query.cache_format,\n'
        '            scale_format=int(ScaleFormat.NVFP4_E4M3) if nvfp4_dsv4 else None,\n'
        '            **kwargs,\n'
        '        )\n',
        "flashinfer _preparation.py: scale_format",
    )

    # --- flashinfer kernel.py ------------------------------------------------
    # The clean base's kernel.py treats every DSV4 cache as the UE8M0 H8/H16
    # packed path and sizes the page payload with the 584-byte FP8 record, so
    # a true-432 NVFP4 cache is rejected ("SM120 sparse MLA cache block stride
    # 27648 is smaller than page payload 37376") and, when the stride check is
    # bypassed, the H8 packed stage overruns the NVFP4 SMEM alias ("DSV4 H8
    # packed KV stage exceeds its shared-memory alias"). The production image
    # carries this kernel.py fix set: it honors ``record_bytes`` for every
    # per-token-contiguous record (including DSV4 NVFP4) and disables the
    # native DSV4 H8/H16 arms for NVFP4 traits so the generic HPB=16 arm is
    # selected.
    kernel = root.parent / "flashinfer/experimental/b12x/attention/_shared/mla/kernel.py"

    # 1. _cache_block_stride_bytes: honor record_bytes for every contiguous
    #    record, not just GLM/DSV41.
    replace(
        kernel,
        '    if is_glm_model_type(model_type) or model_type == ModelType.DSV41:\n'
        '        # GLM-family per-token contiguous record: 656B (ARBITRARY_FP32) or\n'
        '        # 432B (NVFP4_E4M3). ``record_bytes`` comes from traits.kv_gmem_stride.\n'
        '        rec = int(record_bytes) if record_bytes is not None else _GLM_KV_GMEM_STRIDE\n'
        '        expected = int(page_size) * rec\n'
        '    else:\n'
        '        expected = int(page_size) * COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN\n',
        '    if record_bytes is not None:\n'
        '        # Per-token contiguous record (GLM family, DSV41, or DSV4 NVFP4):\n'
        '        # ``record_bytes`` comes from traits.kv_gmem_stride.\n'
        '        rec = int(record_bytes)\n'
        '    elif is_glm_model_type(model_type) or model_type == ModelType.DSV41:\n'
        '        rec = _GLM_KV_GMEM_STRIDE\n'
        '    else:\n'
        '        rec = COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN\n'
        '    expected = int(page_size) * rec\n',
        "flashinfer kernel.py: _cache_block_stride_bytes record_bytes",
    )

    # 2. _sparse_mla_decode_grid_flat_launch: DSV4 H8 arm must be NVFP4-aware.
    replace(
        kernel,
        '    native_dsv4_h8 = (\n'
        '        bool(native_dsv4_h8_override)\n'
        '        if native_dsv4_h8_override is not None\n'
        '        else bool(int(model_type) == int(ModelType.DSV4) and int(valid_hpb) == 8)\n'
        '    )\n',
        '    native_dsv4_h8 = (\n'
        '        bool(native_dsv4_h8_override)\n'
        '        if native_dsv4_h8_override is not None\n'
        '        else bool(\n'
        '            int(model_type) == int(ModelType.DSV4)\n'
        '            and int(valid_hpb) == 8\n'
        '            and int(scale_format) != int(ScaleFormat.NVFP4_E4M3)\n'
        '        )\n'
        '    )\n',
        "flashinfer kernel.py: DSV4 H8 NVFP4 guard (grid flat)",
    )

    # 3. _sparse_mla_decode_grid_flat_launch: DSV4 H16 arm must be NVFP4-aware.
    replace(
        kernel,
        '            and bool(per_token_len)\n'
        '            and _env_dsv4_h16_native_mode() is not False\n'
        '        )\n'
        '    )\n',
        '            and bool(per_token_len)\n'
        '            and _env_dsv4_h16_native_mode() is not False\n'
        '            and int(scale_format) != int(ScaleFormat.NVFP4_E4M3)\n'
        '        )\n'
        '    )\n',
        "flashinfer kernel.py: DSV4 H16 NVFP4 guard (grid flat)",
    )

    # 4. prepare_unified_decode_launch: DSV4 H16 arm must be NVFP4-aware.
    replace(
        kernel,
        '    native_dsv4_h16 = bool(\n'
        '        dsv4_h16_allowed\n'
        '        and (\n'
        '            _dsv4_h16_auto(\n'
        '                rows=rows,\n'
        '                heads=heads,\n'
        '                num_chunks=h8_chunks,\n'
        '                h8_num_splits=h8_splits,\n'
        '                sm_count=sm_count,\n'
        '            )\n'
        '            if h16_mode is None\n'
        '            else h16_mode\n'
        '        )\n'
        '    )\n',
        '    native_dsv4_h16 = bool(\n'
        '        dsv4_h16_allowed\n'
        '        and (\n'
        '            _dsv4_h16_auto(\n'
        '                rows=rows,\n'
        '                heads=heads,\n'
        '                num_chunks=h8_chunks,\n'
        '                h8_num_splits=h8_splits,\n'
        '                sm_count=sm_count,\n'
        '            )\n'
        '            if h16_mode is None\n'
        '            else h16_mode\n'
        '        )\n'
        '        and int(traits.scale_format) != int(ScaleFormat.NVFP4_E4M3)\n'
        '    )\n',
        "flashinfer kernel.py: DSV4 H16 NVFP4 guard (prepare launch)",
    )

    # 5. prepare_unified_decode_launch: DSV4 H8 arm must be NVFP4-aware.
    replace(
        kernel,
        '    native_dsv4_h8 = bool(\n'
        '        int(traits.model_type) == int(ModelType.DSV4)\n'
        '        and heads % 8 == 0\n'
        '        and h8_chunks <= _DSV4_H8_MAX_CHUNKS\n'
        '        and not native_dsv4_h16\n'
        '    )\n',
        '    native_dsv4_h8 = bool(\n'
        '        int(traits.model_type) == int(ModelType.DSV4)\n'
        '        and heads % 8 == 0\n'
        '        and h8_chunks <= _DSV4_H8_MAX_CHUNKS\n'
        '        and not native_dsv4_h16\n'
        '        and int(traits.scale_format) != int(ScaleFormat.NVFP4_E4M3)\n'
        '    )\n',
        "flashinfer kernel.py: DSV4 H8 NVFP4 guard (prepare launch)",
    )

    # --- flashinfer compressed_api.py ----------------------------------------
    # The clean base's compressed_sparse_mla_decode_forward does not accept
    # ``scale_format``, and _validate_compressed_cache_layout always uses the
    # padded 584-byte FP8 page width. The production image threads ``scale_format``
    # through the decode forward and validates a DSV4 NVFP4 cache as contiguous
    # 432-byte records (no padded variant). Without it, _preparation.py's
    # ``run`` raises "compressed_sparse_mla_decode_forward() got an unexpected
    # keyword argument 'scale_format'" during b12x profiling.
    compressed_api = root.parent / "flashinfer/experimental/b12x/attention/_shared/mla/compressed_api.py"

    # 1. Accept scale_format in compressed_sparse_mla_decode_forward.
    replace(
        compressed_api,
        '    mapper_launcher: object | None = None,\n'
        '    prepared=None,\n'
        ') -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:\n',
        '    mapper_launcher: object | None = None,\n'
        '    prepared=None,\n'
        '    scale_format: int | None = None,\n'
        ') -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:\n',
        "flashinfer compressed_api.py: decode_forward scale_format",
    )

    # 2. Thread scale_format into the SWA cache layout validation.
    replace(
        compressed_api,
        '    _validate_compressed_cache_layout(\n'
        '        swa_k_cache,\n'
        '        page_size=swa_page_size,\n'
        '        name="swa_k_cache",\n'
        '        cache_format=cache_format,\n'
        '        cache_kind="swa",\n'
        '        allow_empty=swa_indices_2d.shape[1] == 0,\n'
        '    )\n',
        '    _validate_compressed_cache_layout(\n'
        '        swa_k_cache,\n'
        '        page_size=swa_page_size,\n'
        '        name="swa_k_cache",\n'
        '        cache_format=cache_format,\n'
        '        cache_kind="swa",\n'
        '        allow_empty=swa_indices_2d.shape[1] == 0,\n'
        '        scale_format=scale_format,\n'
        '    )\n',
        "flashinfer compressed_api.py: swa validate scale_format",
    )

    # 3. Thread scale_format into the indexed cache layout validation.
    replace(
        compressed_api,
        '        _validate_compressed_cache_layout(\n'
        '            indexed_k_cache,\n'
        '            page_size=int(indexed_page_size),\n'
        '            name="indexed_k_cache",\n'
        '            cache_format=cache_format,\n'
        '            cache_kind="indexed",\n'
        '            allow_empty=indexed_indices_2d.shape[1] == 0,\n'
        '        )\n',
        '        _validate_compressed_cache_layout(\n'
        '            indexed_k_cache,\n'
        '            page_size=int(indexed_page_size),\n'
        '            name="indexed_k_cache",\n'
        '            cache_format=cache_format,\n'
        '            cache_kind="indexed",\n'
        '            allow_empty=indexed_indices_2d.shape[1] == 0,\n'
        '            scale_format=scale_format,\n'
        '        )\n',
        "flashinfer compressed_api.py: indexed validate scale_format",
    )

    # 4. _validate_compressed_cache_layout: accept scale_format and honor the
    #    DSV4 NVFP4 contiguous 432-byte record width.
    replace(
        compressed_api,
        '    cache_format: str = "deepseek_v4",\n'
        '    cache_kind: str = "swa",\n'
        '    allow_empty: bool = False,\n'
        ') -> None:\n',
        '    cache_format: str = "deepseek_v4",\n'
        '    cache_kind: str = "swa",\n'
        '    allow_empty: bool = False,\n'
        '    scale_format: int | None = None,\n'
        ') -> None:\n',
        "flashinfer compressed_api.py: validate scale_format param",
    )
    replace(
        compressed_api,
        '    from .kv_cache import page_nbytes as cache_page_nbytes\n'
        '\n'
        '    padded_page_nbytes = cache_page_nbytes(\n'
        '        page_size, cache_format=cache_format, cache_kind=cache_kind\n'
        '    )\n'
        '    payload_nbytes = (\n'
        '        page_size * COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN\n'
        '        if cache_format == "deepseek_v4"\n'
        '        else padded_page_nbytes\n'
        '    )\n',
        '    from .traits import ScaleFormat\n'
        '    from .kv_cache import page_nbytes as cache_page_nbytes\n'
        '\n'
        '    if scale_format == int(ScaleFormat.NVFP4_E4M3):\n'
        '        # DSV4 NVFP4 uses contiguous 432-byte records; no padded variant.\n'
        '        padded_page_nbytes = payload_nbytes = int(page_size) * 432\n'
        '    else:\n'
        '        padded_page_nbytes = cache_page_nbytes(\n'
        '            page_size, cache_format=cache_format, cache_kind=cache_kind\n'
        '        )\n'
        '        payload_nbytes = (\n'
        '            page_size * COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN\n'
        '            if cache_format == "deepseek_v4"\n'
        '            else padded_page_nbytes\n'
        '        )\n',
        "flashinfer compressed_api.py: NVFP4 page width",
    )

    # --- flashinfer prefill.py -----------------------------------------------
    # The clean base's _mg_nvfp4 gate only routes GLM-family models through the
    # NVFP4 head-group path, so a DSV4 NVFP4 prefill falls back to the generic
    # UE8M0 arm. The production image also routes DSV4 (same head-group
    # structure as GLM) through the BF16-QK NVFP4 MG arm.
    prefill = root.parent / "flashinfer/experimental/b12x/attention/_shared/mla/prefill.py"
    replace(
        prefill,
        '    _mg_nvfp4 = (\n'
        '        _mg_enabled\n'
        '        and not has_extra\n'
        '        and is_glm_model_type(model_type)\n'
        '        and scale_format == ScaleFormat.NVFP4_E4M3\n'
        '    )\n',
        '    _mg_nvfp4 = (\n'
        '        _mg_enabled\n'
        '        and not has_extra\n'
        '        and model_type in (ModelType.GLM_NSA, ModelType.DSV4)\n'
        '        and scale_format == ScaleFormat.NVFP4_E4M3\n'
        '    )\n',
        "flashinfer prefill.py: DSV4 NVFP4 MG gate",
    )

    # --- flashinfer traits.py ------------------------------------------------
    # The clean base's make_unified_traits only accepts ScaleFormat.UE8M0_BYTE
    # for DSV4; the production image adds a DSV4 NVFP4 branch (432-byte
    # records, kv_gmem_stride=432) so the true-432 nvfp4_ds_mla cache can be
    # prepared. Without it, the prepared DSV4 NVFP4 traits raise
    # "DSV4 requires ScaleFormat.UE8M0_BYTE (footer); got scale_format=2".
    traits = root.parent / "flashinfer/experimental/b12x/attention/_shared/mla/traits.py"
    replace(
        traits,
        '    if model_type == ModelType.DSV4:\n'
        '        if scale_format != ScaleFormat.UE8M0_BYTE:\n'
        '            raise ValueError(\n'
        '                "DSV4 requires ScaleFormat.UE8M0_BYTE (footer); "\n'
        '                f"got scale_format={scale_format!r}"\n'
        '            )\n',
        '    if model_type == ModelType.DSV4:\n'
        '        if scale_format == ScaleFormat.NVFP4_E4M3:\n'
        '            if fp8_rope_requested:\n'
        '                raise ValueError(\n'
        '                    "DSV4 NVFP4 currently requires the 432-byte BF16-RoPE record"\n'
        '                )\n'
        '            if latent_scale_per_token:\n'
        '                raise ValueError(\n'
        '                    "DSV4 NVFP4 does not define a per-token latent scale field"\n'
        '                )\n'
        '            return UnifiedMLATraits(\n'
        '                model_type=ModelType.DSV4,\n'
        '                compute_mode=ComputeMode.BF16,\n'
        '                scale_format=ScaleFormat.NVFP4_E4M3,\n'
        '                d_nope=448,\n'
        '                d_rope=64,\n'
        '                d_v=512,\n'
        '                quant_tile=64,\n'
        '                num_scales=7,\n'
        '                n_v_chunks=8,\n'
        '                nt_per_warp_xv=1,\n'
        '                kv_gmem_stride=432,\n'
        '                kv_smem_stride=288,\n'
        '                q_nope_stride=456,\n'
        '                bi=64,\n'
        '                hpb=16,\n'
        '                block_threads=288,\n'
        '                math_threads=256,\n'
        '                bulk_tx_bytes=26624,\n'
        '                v_has_rope=False,\n'
        '                has_extra_cache=True,\n'
        '                fp8_rope=False,\n'
        '                rope_gmem_offset=304,\n'
        '                rope_payload_bytes=128,\n'
        '                rope_scale_offset=-1,\n'
        '            )\n'
        '        if scale_format != ScaleFormat.UE8M0_BYTE:\n'
        '            raise ValueError(\n'
        '                "DSV4 requires ScaleFormat.UE8M0_BYTE or NVFP4_E4M3; "\n'
        '                f"got scale_format={scale_format!r}"\n'
        '            )\n',
        "flashinfer traits.py: DSV4 NVFP4 branch",
    )

    # --- compressor.py -------------------------------------------------------
    # The clean base asserts that fp4 cache is only for the indexer (head=128);
    # the overlay relaxes this so the MLA path (head=512) can use the true-432
    # NVFP4 record, and it keeps cutedsl for the non-fp4 (padded/FP8) path.
    replace(
        comp,
        '        if self.head_dim == 512:\n'
        '            assert not use_fp4_cache, (\n'
        '                "MXFP4 cache is only supported for indexer (head=128)"\n'
        '            )\n'
        '            self._quant_block = 64\n'
        '            self._token_stride = self.nope_head_dim + self.rope_head_dim * 2\n'
        '            self._scale_dim = self.nope_head_dim // 64 + 1  # 7 real + 1 pad\n',
        '        if self.head_dim == 512:\n'
        '            if use_fp4_cache:\n'
        '                self._quant_block = 16\n'
        '                self._token_stride = 432\n'
        '                self._scale_dim = 32\n'
        '            else:\n'
        '                self._quant_block = 64\n'
        '                self._token_stride = self.nope_head_dim + self.rope_head_dim * 2\n'
        '                self._scale_dim = self.nope_head_dim // 64 + 1  # 7 real + 1 pad\n',
        "compressor.py: head=512 fp4 cache",
    )

    replace(
        comp,
        '        # cutedsl (head=512) accepts the full-cache flags; triton (indexer/AMD)\n'
        '        # does not, so the two callables have different signatures.\n'
        '        compress_norm_rope_store_fn: Any\n'
        '        if current_platform.is_cuda() and self.head_dim == 512:\n',
        '        # cutedsl (head=512) accepts the full-cache flags; triton (indexer/AMD)\n'
        '        # does not, so the two callables have different signatures. NVFP4 uses\n'
        '        # the triton kernel (like the recipe) because the cutedsl C4/C128 store\n'
        '        # kernels are FP8-only (quant_block=64/token_stride=576/scale_dim=8).\n'
        '        compress_norm_rope_store_fn: Any\n'
        '        if current_platform.is_cuda() and self.head_dim == 512 and not self.use_fp4_cache:\n',
        "compressor.py: cutedsl guard",
    )

    # --- fused_compress_quant_cache.py ----------------------------------------
    # The clean base's _FUSED_KV_COMPRESS_NORM_ROPE_INSERT_INDEXER_TRITON_KERNEL
    # only writes the legacy FP8 UE8M0 record (quant_block=64, token_stride=576).
    # The production image reorders the kernel to RoPE-then-quant and adds the
    # DSV4 NVFP4 branch (quant_block=16, token_stride=432, scale_dim=32) that
    # writes the 432-byte record: 256B E2M1 + 32B E4M3 group scales + 16B pad
    # + 128B BF16 RoPE. Without it, the NVFP4 compressor (patched above) passes
    # quant_block=16/432/32 into a kernel that quantizes pre-RoPE and writes the
    # FP8 record, corrupting the cache -> drafter acceptance 0.
    fcq = root.parent / "vllm/models/deepseek_v4/common/ops/fused_compress_quant_cache.py"
    replace(
        fcq,
        '    # FP8 UE8M0 quant: cast fp32 \u2192 bf16 \u2192 fp32 before quant to match reference.\n'
        '    N_QUANT_BLOCKS: tl.constexpr = TRITON_BLOCK_SIZE // QUANT_BLOCK\n'
        '    N_NOPE_BLOCKS: tl.constexpr = NOPE_HEAD_DIM // QUANT_BLOCK  # 7\n'
        '    INV_FP8_MAX: tl.constexpr = 1.0 / FP8_MAX\n'
        '\n'
        '    quant_input = normed.to(tl.bfloat16).to(tl.float32)\n'
        '    quant_2d = tl.reshape(quant_input, (N_QUANT_BLOCKS, QUANT_BLOCK))\n'
        '    abs_2d = tl.abs(quant_2d)\n'
        '    block_absmax = tl.max(abs_2d, axis=1)  # [N_QUANT_BLOCKS] fp32\n'
        '    block_absmax = tl.maximum(block_absmax, 1e-4)\n'
        '\n'
        '    raw_scales = block_absmax * INV_FP8_MAX\n'
        '    exponents = tl.ceil(tl.log2(raw_scales))\n'
        '    inv_scales = tl.exp2(-exponents)\n'
        '    inv_scales_col = tl.reshape(inv_scales, (N_QUANT_BLOCKS, 1))\n'
        '    x_scaled = quant_2d * inv_scales_col\n'
        '    x_clamped = tl.clamp(x_scaled, -FP8_MAX, FP8_MAX)\n'
        '    x_fp8 = x_clamped.to(tl.float8e4nv)\n'
        '    x_uint8 = x_fp8.to(tl.uint8, bitcast=True)\n'
        '    x_uint8_flat = tl.reshape(x_uint8, (TRITON_BLOCK_SIZE,))\n'
        '\n'
        '    nope_mask = block < NOPE_HEAD_DIM\n'
        '    tl.store(fp8_ptr + block, x_uint8_flat, mask=nope_mask)\n'
        '\n'
        '    scale_idx = tl.arange(0, N_QUANT_BLOCKS)\n'
        '    encoded = exponents + 127.0\n'
        '    max_encoded: tl.constexpr = 254.0 if SANITIZE_CACHE_NANS else 255.0\n'
        '    encoded = tl.maximum(tl.minimum(encoded, max_encoded), 0.0)\n'
        '    tl.store(\n'
        '        scale_ptr + scale_idx,\n'
        '        encoded.to(tl.uint8),\n'
        '        mask=scale_idx < N_NOPE_BLOCKS,\n'
        '    )\n'
        '    tl.store(scale_ptr + N_NOPE_BLOCKS, tl.zeros((), dtype=tl.uint8))\n'
        '\n'
        '    # Register-based GPT-J RoPE in fp32.\n'
        '    NUM_PAIRS: tl.constexpr = TRITON_BLOCK_SIZE // 2\n'
        '    NOPE_PAIRS: tl.constexpr = NOPE_HEAD_DIM // 2\n'
        '\n'
        '    pair_2d = tl.reshape(normed, (NUM_PAIRS, 2))\n'
        '    even, odd = tl.split(pair_2d)  # each [NUM_PAIRS] fp32\n'
        '\n'
        '    pair_idx = tl.arange(0, NUM_PAIRS)\n'
        '    rope_pair_local = pair_idx - NOPE_PAIRS\n'
        '    is_rope_pair = rope_pair_local >= 0\n'
        '    cs_idx = tl.maximum(rope_pair_local, 0)\n'
        '\n'
        '    compressed_pos = (position // COMPRESS_RATIO) * COMPRESS_RATIO\n'
        '    cache_base = cos_sin_cache_ptr + compressed_pos * cos_sin_stride\n'
        '    cos_v = tl.load(cache_base + cs_idx, mask=is_rope_pair, other=1.0)\n'
        '    sin_v = tl.load(cache_base + HALF_ROPE + cs_idx, mask=is_rope_pair, other=0.0)\n'
        '\n'
        '    new_even = even * cos_v - odd * sin_v\n'
        '    new_odd = odd * cos_v + even * sin_v\n'
        '    result = tl.interleave(new_even, new_odd)  # [TRITON_BLOCK_SIZE] fp32\n'
        '    if SANITIZE_CACHE_NANS:\n'
        '        result = tl.where(result == result, result, 0.0)\n'
        '\n'
        '    # Store rotated rope portion as bf16 into the cache\'s bf16 area.\n'
        '    bf16_ptr = (fp8_ptr + NOPE_HEAD_DIM).to(tl.pointer_type(tl.bfloat16))\n'
        '    rope_local = block - NOPE_HEAD_DIM\n'
        '    is_rope = (block >= NOPE_HEAD_DIM) & mask\n'
        '    tl.store(bf16_ptr + rope_local, result.to(tl.bfloat16), mask=is_rope)\n',
        '    # Register-based GPT-J RoPE in fp32.\n'
        '    NUM_PAIRS: tl.constexpr = TRITON_BLOCK_SIZE // 2\n'
        '    NOPE_PAIRS: tl.constexpr = NOPE_HEAD_DIM // 2\n'
        '\n'
        '    pair_2d = tl.reshape(normed, (NUM_PAIRS, 2))\n'
        '    even, odd = tl.split(pair_2d)  # each [NUM_PAIRS] fp32\n'
        '\n'
        '    pair_idx = tl.arange(0, NUM_PAIRS)\n'
        '    rope_pair_local = pair_idx - NOPE_PAIRS\n'
        '    is_rope_pair = rope_pair_local >= 0\n'
        '    cs_idx = tl.maximum(rope_pair_local, 0)\n'
        '\n'
        '    compressed_pos = (position // COMPRESS_RATIO) * COMPRESS_RATIO\n'
        '    cache_base = cos_sin_cache_ptr + compressed_pos * cos_sin_stride\n'
        '    cos_v = tl.load(cache_base + cs_idx, mask=is_rope_pair, other=1.0)\n'
        '    sin_v = tl.load(cache_base + HALF_ROPE + cs_idx, mask=is_rope_pair, other=0.0)\n'
        '\n'
        '    new_even = even * cos_v - odd * sin_v\n'
        '    new_odd = odd * cos_v + even * sin_v\n'
        '    result = tl.interleave(new_even, new_odd)  # [TRITON_BLOCK_SIZE] fp32\n'
        '    if SANITIZE_CACHE_NANS:\n'
        '        result = tl.where(result == result, result, 0.0)\n'
        '\n'
        '    quant_input = result.to(tl.bfloat16).to(tl.float32)\n'
        '\n'
        '    if QUANT_BLOCK == 16:\n'
        '        # DSV4 NVFP4 record: 256B E2M1 + 32B E4M3 group scales + 16B pad\n'
        '        # + 128B BF16 RoPE. The complete rotated 512-D latent is quantized so V\n'
        '        # consumes all dimensions; K reads dimensions 0:448 plus the BF16 tail.\n'
        '        tl.static_assert(TOKEN_STRIDE == 432)\n'
        '        tl.static_assert(SCALE_DIM == 32)\n'
        '        quant_3d = tl.reshape(quant_input, (32, 8, 2))\n'
        '        lo, hi = tl.split(quant_3d)\n'
        '        amax = tl.maximum(tl.max(tl.abs(lo), axis=1), tl.max(tl.abs(hi), axis=1))\n'
        '        raw_scale = tl.maximum(amax * (1.0 / 6.0), 2**-126)\n'
        '        scale_fp8 = raw_scale.to(tl.float8e4nv)\n'
        '        scale_f32 = scale_fp8.to(tl.float32)\n'
        '        inv_scale = tl.reshape(1.0 / scale_f32, (32, 1))\n'
        '        packed = _fp32x2_to_fp4x2(lo * inv_scale, hi * inv_scale)\n'
        '        tl.store(fp8_ptr + tl.arange(0, 256), tl.reshape(packed, (256,)))\n'
        '        tl.store(\n'
        '            fp8_ptr + 256 + tl.arange(0, 32),\n'
        '            scale_fp8.to(tl.uint8, bitcast=True),\n'
        '        )\n'
        '        tl.store(fp8_ptr + 288 + tl.arange(0, 16), 0)\n'
        '        rope_ptr = (fp8_ptr + 304).to(tl.pointer_type(tl.bfloat16))\n'
        '        rope_local = block - NOPE_HEAD_DIM\n'
        '        tl.store(\n'
        '            rope_ptr + rope_local,\n'
        '            result.to(tl.bfloat16),\n'
        '            mask=(block >= NOPE_HEAD_DIM) & mask,\n'
        '        )\n'
        '    else:\n'
        '        # Legacy DSV4 FP8 record: page-major 576B payload rows followed by an\n'
        '        # 8B-per-token UE8M0 footer region.\n'
        '        N_QUANT_BLOCKS: tl.constexpr = TRITON_BLOCK_SIZE // QUANT_BLOCK\n'
        '        N_NOPE_BLOCKS: tl.constexpr = NOPE_HEAD_DIM // QUANT_BLOCK  # 7\n'
        '        INV_FP8_MAX: tl.constexpr = 1.0 / FP8_MAX\n'
        '\n'
        '        quant_2d = tl.reshape(quant_input, (N_QUANT_BLOCKS, QUANT_BLOCK))\n'
        '        abs_2d = tl.abs(quant_2d)\n'
        '        block_absmax = tl.max(abs_2d, axis=1)  # [N_QUANT_BLOCKS] fp32\n'
        '        block_absmax = tl.maximum(block_absmax, 1e-4)\n'
        '\n'
        '        raw_scales = block_absmax * INV_FP8_MAX\n'
        '        exponents = tl.ceil(tl.log2(raw_scales))\n'
        '        inv_scales = tl.exp2(-exponents)\n'
        '        inv_scales_col = tl.reshape(inv_scales, (N_QUANT_BLOCKS, 1))\n'
        '        x_scaled = quant_2d * inv_scales_col\n'
        '        x_clamped = tl.clamp(x_scaled, -FP8_MAX, FP8_MAX)\n'
        '        x_fp8 = x_clamped.to(tl.float8e4nv)\n'
        '        x_uint8 = x_fp8.to(tl.uint8, bitcast=True)\n'
        '        x_uint8_flat = tl.reshape(x_uint8, (TRITON_BLOCK_SIZE,))\n'
        '\n'
        '        nope_mask = block < NOPE_HEAD_DIM\n'
        '        tl.store(fp8_ptr + block, x_uint8_flat, mask=nope_mask)\n'
        '\n'
        '        scale_idx = tl.arange(0, N_QUANT_BLOCKS)\n'
        '        encoded = exponents + 127.0\n'
        '        max_encoded: tl.constexpr = 254.0 if SANITIZE_CACHE_NANS else 255.0\n'
        '        encoded = tl.maximum(tl.minimum(encoded, max_encoded), 0.0)\n'
        '        tl.store(\n'
        '            scale_ptr + scale_idx,\n'
        '            encoded.to(tl.uint8),\n'
        '            mask=scale_idx < N_NOPE_BLOCKS,\n'
        '        )\n'
        '        tl.store(scale_ptr + N_NOPE_BLOCKS, tl.zeros((), dtype=tl.uint8))\n'
        '\n'
        '        # Store rotated rope portion as bf16 into the cache\'s bf16 area.\n'
        '        bf16_ptr = (fp8_ptr + NOPE_HEAD_DIM).to(tl.pointer_type(tl.bfloat16))\n'
        '        rope_local = block - NOPE_HEAD_DIM\n'
        '        is_rope = (block >= NOPE_HEAD_DIM) & mask\n'
        '        tl.store(bf16_ptr + rope_local, result.to(tl.bfloat16), mask=is_rope)\n',
        "fused_compress_quant_cache.py: NVFP4 record branch",
    )

    print(f"[{MARKER}] done")


if __name__ == "__main__":
    main()
