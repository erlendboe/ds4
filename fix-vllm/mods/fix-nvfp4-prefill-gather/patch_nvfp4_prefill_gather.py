#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Route the DSV4 NVFP4 prefill gather to the NVFP4-aware GLM gather.

Bug: the b12x prefill dispatch routes the DSV4 NVFP4 (432-byte record) path to
``io_issue_gather_dsv4_nope`` because ``is_glm``/``is_dsv41`` are False for
ModelType.DSV4.  That helper hardcodes the fp8 geometry (576/448), so the
432-byte NVFP4 records are read at the wrong per-token stride.  The fix routes
the NVFP4 arm to ``io_issue_gather_glm_mg`` and makes the two ``has_extra``
branches pass ``dsv41=is_dsv41`` so the NVFP4 arm does not take the DSV4.1
(528/288) sub-branch.

Each replacement below is anchored with enough surrounding context to match
exactly ONE site (the two ``has_extra`` branches are distinguished by their
``extra_kv_cache_u8`` vs ``kv_cache_u8`` source and their
``dsv41_swa=False`` vs ``dsv41_swa=True`` flag).  Every anchor is asserted to
appear exactly once, so a partial/ambiguous match fails loudly instead of
silently patching the wrong branch.

Idempotent.  Run against the b12x prefill_mg.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

DEFAULT = Path(
    "/usr/local/lib/python3.12/dist-packages/flashinfer/experimental/b12x/"
    "attention/_shared/mla/prefill_mg.py"
)

MARKER = "# NVFP4_PREFILL_GATHER_FIX\n"

# (old, new, expected_count).  Each old includes 3-4 lines of context so the
# two has_extra branches are unambiguous.
REPLACEMENTS = [
    # 1. prologue: tile-0 gather over the MAIN cache (16-space indent, topk_row).
    (
        "                if cutlass.const_expr(is_glm or is_dsv41):\n"
        "                    io_issue_gather_glm_mg(\n"
        "                        kv_cache_u8,\n"
        "                        topk_row,\n",
        "                if cutlass.const_expr(is_glm or is_dsv41 or is_nvfp4):\n"
        "                    io_issue_gather_glm_mg(\n"
        "                        kv_cache_u8,\n"
        "                        topk_row,\n",
        1,
    ),
    # 2. has_extra EXTRA (c128a) section gather (extra_kv_cache_u8/extra_row).
    (
        "                            if cutlass.const_expr(is_dsv41):\n"
        "                                io_issue_gather_glm_mg(\n"
        "                                    extra_kv_cache_u8,\n"
        "                                    extra_row,\n",
        "                            if cutlass.const_expr(is_dsv41 or is_nvfp4):\n"
        "                                io_issue_gather_glm_mg(\n"
        "                                    extra_kv_cache_u8,\n"
        "                                    extra_row,\n",
        1,
    ),
    # 3. has_extra MAIN section gather (kv_cache_u8/topk_row, 24-space indent).
    (
        "                            if cutlass.const_expr(is_dsv41):\n"
        "                                io_issue_gather_glm_mg(\n"
        "                                    kv_cache_u8,\n"
        "                                    topk_row,\n",
        "                            if cutlass.const_expr(is_dsv41 or is_nvfp4):\n"
        "                                io_issue_gather_glm_mg(\n"
        "                                    kv_cache_u8,\n"
        "                                    topk_row,\n",
        1,
    ),
    # 4. non-extra main gather (kv_cache_u8/topk_row, 24-space indent).
    (
        "                        if cutlass.const_expr(is_glm):\n"
        "                            io_issue_gather_glm_mg(\n"
        "                                kv_cache_u8,\n"
        "                                topk_row,\n",
        "                        if cutlass.const_expr(is_glm or is_nvfp4):\n"
        "                            io_issue_gather_glm_mg(\n"
        "                                kv_cache_u8,\n"
        "                                topk_row,\n",
        1,
    ),
    # 5. has_extra EXTRA branch: dsv41 flag must be the runtime value.
    (
        "                                    dsv41=True,\n"
        "                                    dsv41_swa=False,\n",
        "                                    dsv41=is_dsv41,\n"
        "                                    dsv41_swa=False,\n",
        1,
    ),
    # 6. has_extra MAIN branch: dsv41 flag must be the runtime value.
    (
        "                                    dsv41=True,\n"
        "                                    dsv41_swa=True,\n",
        "                                    dsv41=is_dsv41,\n"
        "                                    dsv41_swa=True,\n",
        1,
    ),
]


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    src = path.read_text()
    if MARKER in src:
        print("  [skip] already patched")
        return 0

    for old, new, want in REPLACEMENTS:
        n = src.count(old)
        if n != want:
            print(
                f"  [error] anchor count {n} != {want} for {old.splitlines()[0].strip()!r}",
                file=sys.stderr,
            )
            return 2
        src = src.replace(old, new, want)
        print(f"  [patch] {old.splitlines()[0].strip()!r}")

    # Post-verify: no stale anchors remain and the new arms are present.
    for old, _new, _want in REPLACEMENTS:
        if old in src:
            print(f"  [error] stale anchor remains: {old.splitlines()[0].strip()!r}",
                  file=sys.stderr)
            return 3

    path.write_text(MARKER + src)
    print("  [verify] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
