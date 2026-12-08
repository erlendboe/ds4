#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Fix the dropped dual-cache ``rope_delta`` in the b12x NVFP4 prefill QK-RoPE.

Background
----------
The b12x prefill kernel walks the compressed MLA cache in two sections when
``has_extra`` is set (the DSV4 dual-cache union): the MAIN cache for tiles
``< num_main_tiles`` and the EXTRA (indexed/c128a) cache for the remaining
tiles.  The main-loop prologue resolves the section by computing a scalar byte
delta between the two caches' base pointers::

    rope_cache = kv_cache_u8
    rope_pbs = Int32(self.page_block_size)
    rope_stride = stride_kv_block
    rope_delta = Int64(0)
    if has_extra and ci >= num_main_tiles:
        rope_pbs = Int32(self.pbs_extra)
        rope_stride = stride_extra_kv_block
        rope_delta = get_ptr_as_int64(extra_kv_cache_u8, Int64(0)) \\
                   - get_ptr_as_int64(kv_cache_u8, Int64(0))

and the DSV4 QK-RoPE helper ``s2_qk_rope_global_mg_dsv4`` takes that delta as a
positional ``base_delta`` and adds it to the rope base::

    rope_base = _dsv4_rope_base_off(...) + base_delta

The NVFP4 path, however, takes the *other* QK-RoPE helper —
``s2_qk_rope_regs_mg_glm`` — whose signature has no ``base_delta`` and whose
body never applies ``rope_delta``.  So for NVFP4 EXTRA tiles the rope operand
is read from the MAIN cache base pointer while the page size / block stride
have already been switched to the EXTRA cache's geometry.  That pointer /
geometry mismatch corrupts the QK-RoPE term for every dual-cache EXTRA tile,
which is exactly the long-prompt gibberish that only shows up on the true
432-byte NVFP4 path (the padded 584 path uses the DSV4 helper and is fine).

The pre-refactor b12x code handled this by threading the extra cache pointer
into ``s2_qk_rope_regs_mg_glm`` and selecting it per tile.  The refactor to a
scalar ``base_delta`` was applied to the DSV4 helper but not to the GLM/NVFP4
helper.  This patch restores the plumbing.

Fix
---
1. ``s2_qk_rope_regs_mg_glm``: add keyword-only ``base_delta: Int64 = Int64(0)``
   and add it to ``rope_base`` in both geometry branches.
2. Both ``s2_qk_rope_regs_mg_glm`` call sites: pass ``base_delta=rope_delta``.

Every anchor is asserted to appear exactly the expected number of times, so a
base-image change fails loudly instead of silently mis-patching.

Idempotent.  Run against the flashinfer b12x ``prefill_mg.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

DEFAULT = Path(
    "/usr/local/lib/python3.12/dist-packages/flashinfer/experimental/b12x/"
    "attention/_shared/mla/prefill_mg.py"
)

MARKER = "# NVFP4_ROPE_DELTA_FIX\n"

# (old, new, expected_count)
REPLACEMENTS = [
    # 1. Signature: add the keyword-only base_delta.  The docstring line makes
    #    this anchor unique to the GLM helper (the _nvfp4_rope_base_off helper
    #    above also ends with ``fp8_rope: ... = False,``).
    (
        "    scale_format: cutlass.Constexpr = 1,\n"
        "    fp8_rope: cutlass.Constexpr = False,\n"
        "):\n"
        '    """GLM MG QK-RoPE. Mirrors ``s2_qk_rope_regs_mg_dsv4`` (registerized Q-rope A,\n',
        "    scale_format: cutlass.Constexpr = 1,\n"
        "    fp8_rope: cutlass.Constexpr = False,\n"
        "    base_delta: Int64 = Int64(0),\n"
        "):\n"
        '    """GLM MG QK-RoPE. Mirrors ``s2_qk_rope_regs_mg_dsv4`` (registerized Q-rope A,\n',
        1,
    ),
    # 2. Apply the delta to the rope base in both geometry branches.
    (
        "    if cutlass.const_expr(scale_format == 2):\n"
        "        rope_base = _nvfp4_rope_base_off(\n"
        "            idx,\n"
        "            page_block_size,\n"
        "            stride_kv_block,\n"
        "            fp8_rope=fp8_rope,\n"
        "        )\n"
        "    else:\n"
        "        rope_base = _glm_rope_base_off(idx, page_block_size, stride_kv_block)\n",
        "    if cutlass.const_expr(scale_format == 2):\n"
        "        rope_base = _nvfp4_rope_base_off(\n"
        "            idx,\n"
        "            page_block_size,\n"
        "            stride_kv_block,\n"
        "            fp8_rope=fp8_rope,\n"
        "        ) + base_delta\n"
        "    else:\n"
        "        rope_base = _glm_rope_base_off(idx, page_block_size, stride_kv_block) + base_delta\n",
        1,
    ),
    # 3. Both call sites are textually identical; forward rope_delta.
    (
        "                        qk0, qk1 = s2_qk_rope_regs_mg_glm(\n"
        "                            qk0,\n"
        "                            qk1,\n"
        "                            q_rope_regs0,\n"
        "                            q_rope_regs1,\n"
        "                            rope_cache,\n"
        "                            index_base_ptr,\n"
        "                            warp_first_cand,\n"
        "                            lane,\n"
        "                            rope_pbs,\n"
        "                            rope_stride,\n"
        "                            d_rope=t.d_rope,\n"
        "                            n_hg=n_hg,\n"
        "                            valid_hpb=self.valid_hpb,\n"
        "                            scale_format=t.scale_format,\n"
        "                            fp8_rope=t.fp8_rope,\n"
        "                        )\n",
        "                        qk0, qk1 = s2_qk_rope_regs_mg_glm(\n"
        "                            qk0,\n"
        "                            qk1,\n"
        "                            q_rope_regs0,\n"
        "                            q_rope_regs1,\n"
        "                            rope_cache,\n"
        "                            index_base_ptr,\n"
        "                            warp_first_cand,\n"
        "                            lane,\n"
        "                            rope_pbs,\n"
        "                            rope_stride,\n"
        "                            d_rope=t.d_rope,\n"
        "                            n_hg=n_hg,\n"
        "                            valid_hpb=self.valid_hpb,\n"
        "                            scale_format=t.scale_format,\n"
        "                            fp8_rope=t.fp8_rope,\n"
        "                            base_delta=rope_delta,\n"
        "                        )\n",
        2,
    ),
]


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    src = path.read_text()

    if MARKER in src:
        print("  [skip] already patched")
        return 0

    for i, (old, new, want) in enumerate(REPLACEMENTS, 1):
        got = src.count(old)
        if got != want:
            print(
                f"  [error] replacement {i}: anchor count {got} != {want}",
                file=sys.stderr,
            )
            print(f"  anchor head: {old.splitlines()[0]!r}", file=sys.stderr)
            return 2
        src = src.replace(old, new)
        print(f"  [patch] replacement {i} ({want} site(s))")

    # Post-verify: no stale anchors remain, and the fix is present.
    for i, (old, _new, _want) in enumerate(REPLACEMENTS, 1):
        if old in src:
            print(f"  [error] replacement {i} anchor still present", file=sys.stderr)
            return 3
    if "base_delta: Int64 = Int64(0)," not in src:
        print("  [error] base_delta parameter not added", file=sys.stderr)
        return 3
    if src.count("base_delta=rope_delta,") != 2:
        print("  [error] base_delta=rope_delta not forwarded at both sites", file=sys.stderr)
        return 3

    path.write_text(MARKER + src)
    print(f"  [done] patched {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
