#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Patch the B12x indexed_page_size computation.

The MLA cache is allocated with a kernel block size that may differ from
``cache_config.block_size`` (which core.py reduces to the min prefix-cacheable
group block size, e.g. 64).  Deriving the indexed page size from the reduced
``cache_config.block_size`` can yield 0 when ``compress_ratio`` is large
(``64 // 128 == 0``), which raises
``indexed_k_cache page_size must be positive, got 0``.

Use the actual MLA cache block size (``indexed_cache.shape[1]``) instead so the
indexed page size is always positive and matches the cache geometry.  Note that
``indexed_cache.shape[1]`` already reflects the compression ratio (it equals
``block_size // compress_ratio``), so it must NOT be divided again.
"""
import re
import sys

TARGET = (
    "vllm/models/deepseek_v4/nvidia/b12x.py"
)

OLD = """        indexed_page_size = (
            int(self.vllm_config.cache_config.block_size) // self.compress_ratio
            if indexed_cache is not None
            else swa_page_size
        )"""

OLD_DIVIDED = """        indexed_page_size = (
            int(indexed_cache.shape[1]) // self.compress_ratio
            if indexed_cache is not None
            else swa_page_size
        )"""

NEW = """        indexed_page_size = (
            int(indexed_cache.shape[1])
            if indexed_cache is not None
            else swa_page_size
        )"""


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: patch_b12x.py <python_root>")
        return 2
    root = sys.argv[1].rstrip("/")
    path = f"{root}/{TARGET}"
    with open(path, "r") as f:
        src = f.read()
    if NEW in src:
        print(f"{path} already patched")
        return 0
    if OLD in src:
        src = src.replace(OLD, NEW, 1)
    elif OLD_DIVIDED in src:
        src = src.replace(OLD_DIVIDED, NEW, 1)
    else:
        print(f"OLD block not found in {path}")
        return 1
    with open(path, "w") as f:
        f.write(src)
    print(f"patched {path}")
    return 0
    src = src.replace(OLD, NEW, 1)
    with open(path, "w") as f:
        f.write(src)
    print(f"patched {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
