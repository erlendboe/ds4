#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Fix the DSV4 NVFP4 (432-byte) cache block-stride derivation in b12x MLA.

The b12x ``_cache_block_stride_bytes`` helpers derive the per-page byte stride
from ``COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN`` (584) unless the cache is GLM or
DSV41.  DSV4 NVFP4 uses 432-byte records, so the derived stride is 584/432 =
1.35x too large and long sequences read the wrong cache page -> garbage
attention above ~4600 tokens.  The padded 584 path works because 584 == 584.

The fix is deliberately narrow: only override the geometry when the supplied
``record_bytes`` is present AND differs from 584.  That keeps the padded path
(record_bytes == 584) byte-identical to before, while the true-432 path gets
the correct 432-byte geometry.  DSV41 keeps its existing 288-byte extra record.

Four sites:
  1. prefill.py   ``_cache_block_stride_bytes``  (main cache stride).
  2. prefill_mg.py ``_cache_block_stride_bytes`` (main cache stride).
  3. prefill_mg.py extra-cache call site  -> pass record_bytes.
  4. kernel.py (decode) extra-cache call site -> pass record_bytes for DSV4.
"""

import sys
from pathlib import Path

DEFAULT = Path(
    "/usr/local/lib/python3.12/dist-packages/flashinfer/experimental/b12x/"
    "attention/_shared/mla"
)

MARKER = "# NVFP4_BLOCK_STRIDE_FIX\n"

# file -> list of (old, new)
REPLACEMENTS = {
    "prefill.py": [
        (
            "    if is_glm_model_type(model_type) or model_type == ModelType.DSV41:\n"
            "        # GLM-family per-token contiguous record: 656B (ARBITRARY_FP32) or\n"
            "        # 432B (NVFP4_E4M3). ``record_bytes`` comes from traits.kv_gmem_stride.\n"
            "        rec = int(record_bytes) if record_bytes is not None else _GLM_KV_GMEM_STRIDE\n"
            "        expected = int(page_size) * rec\n"
            "    else:\n"
            "        expected = int(page_size) * COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN\n",
            "    if is_glm_model_type(model_type) or model_type == ModelType.DSV41 or (\n"
            "        record_bytes is not None\n"
            "        and int(record_bytes) != COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN\n"
            "    ):\n"
            "        # GLM-family per-token contiguous record: 656B (ARBITRARY_FP32) or\n"
            "        # 432B (NVFP4_E4M3). ``record_bytes`` comes from traits.kv_gmem_stride.\n"
            "        # DSV4 NVFP4 (432B) is neither GLM nor DSV41 but is a per-token\n"
            "        # contiguous record too; include it so its page stride is 432B.\n"
            "        rec = int(record_bytes) if record_bytes is not None else _GLM_KV_GMEM_STRIDE\n"
            "        expected = int(page_size) * rec\n"
            "    else:\n"
            "        expected = int(page_size) * COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN\n",
        ),
    ],
    "prefill_mg.py": [
        (
            "    if is_glm:\n"
            "        # GLM-family per-token contiguous record: 656B (ARBITRARY_FP32) or\n"
            "        # 432B (NVFP4_E4M3). ``record_bytes`` comes from traits.kv_gmem_stride.\n"
            "        rec = int(record_bytes) if record_bytes is not None else _GLM_IO_STRIDE\n"
            "        expected = int(page_size) * rec\n"
            "    else:\n"
            "        expected = int(page_size) * COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN\n",
            "    if is_glm or (\n"
            "        record_bytes is not None\n"
            "        and int(record_bytes) != COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN\n"
            "    ):\n"
            "        # GLM-family per-token contiguous record: 656B (ARBITRARY_FP32) or\n"
            "        # 432B (NVFP4_E4M3). ``record_bytes`` comes from traits.kv_gmem_stride.\n"
            "        # DSV4 NVFP4 (432B) is neither GLM nor DSV41 but is a per-token\n"
            "        # contiguous record too; include it so its page stride is 432B.\n"
            "        rec = int(record_bytes) if record_bytes is not None else _GLM_IO_STRIDE\n"
            "        expected = int(page_size) * rec\n"
            "    else:\n"
            "        expected = int(page_size) * COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN\n",
        ),
        (
            "                stride_extra_kv_block = _cache_block_stride_bytes(\n"
            "                    extra_kv_cache,\n"
            "                    page_size=pbs_extra,\n"
            "                    is_glm=False,\n"
            "                )\n",
            "                stride_extra_kv_block = _cache_block_stride_bytes(\n"
            "                    extra_kv_cache,\n"
            "                    page_size=pbs_extra,\n"
            "                    is_glm=False,\n"
            "                    record_bytes=int(traits.kv_gmem_stride),\n"
            "                )\n",
        ),
    ],
    "kernel.py": [
        (
            "        stride_extra_kv_block = _cache_block_stride_bytes(\n"
            "            indexed_k_cache,\n"
            "            page_size=pbs_extra,\n"
            "            model_type=int(model_type),\n"
            "            record_bytes=288 if model_type == ModelType.DSV41 else None,\n"
            "        )\n",
            "        stride_extra_kv_block = _cache_block_stride_bytes(\n"
            "            indexed_k_cache,\n"
            "            page_size=pbs_extra,\n"
            "            model_type=int(model_type),\n"
            "            record_bytes=(\n"
            "                288\n"
            "                if model_type == ModelType.DSV41\n"
            "                else int(traits.kv_gmem_stride)\n"
            "            ),\n"
            "        )\n",
        ),
    ],
}


def main() -> int:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    if not base.is_dir():
        raise SystemExit(f"ERROR: {base} is not a directory")
    changed = 0
    for name, pairs in REPLACEMENTS.items():
        path = base / name
        if not path.is_file():
            raise SystemExit(f"ERROR: missing {path}")
        src = path.read_text()
        if MARKER in src:
            print(f"[nvfp4-block-stride] {name}: already patched")
            continue
        for old, new in pairs:
            n = src.count(old)
            if n != 1:
                raise SystemExit(
                    f"ERROR: anchor appears {n} times in {name}:\n{old[:120]!r}"
                )
            src = src.replace(old, new)
        path.write_text(MARKER + src)
        changed += 1
        print(f"[nvfp4-block-stride] patched {name}")
    return 0 if changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
