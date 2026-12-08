#!/usr/bin/env python3
"""Restore the dropped dual-cache ``rope_delta`` in the SparkInfer NVFP4 prefill.

This is the SparkInfer twin of ``fix-nvfp4-rope-delta`` (which patches the
FlashInfer b12x ``prefill_mg.py``).  The ``port-sparkinfer-mla`` mod installs a
pure-Python snapshot of the SM120 sparse-MLA prefill that predates the
``base_delta`` refactor.  Without this fix the true 432-byte NVFP4 dual-cache
prefill corrupts the QK-RoPE term for every EXTRA (indexed / c128a) tile and the
model emits gibberish on *any* prompt near the sliding-window + image boundary,
while decode stays correct (a different kernel).

Background
----------
The prefill kernel walks the cache in two sections when ``has_extra`` is set
(the DSV4 dual-cache union): the MAIN cache for tiles ``< num_main_tiles`` and
the EXTRA cache for the rest.  The prologue resolves the section by a scalar
byte delta between the two caches' base pointers::

    rope_delta = Int64(0)
    if has_extra and ci >= num_main_tiles:
        rope_pbs    = Int32(self.pbs_extra)
        rope_stride = stride_extra_kv_block
        rope_delta  = get_ptr_as_int64(extra_kv_cache_u8, 0) \\
                    - get_ptr_as_int64(kv_cache_u8, 0)

and the NVFP4 QK-RoPE helper ``s2_qk_rope_regs_mg_glm`` must add that delta to
its rope base.  The snapshot shipped by ``port-sparkinfer-mla`` neither computes
``rope_delta`` nor threads it into the helper.

Fix (scoped to the NVFP4 / GLM QK-RoPE helper used by the 432-byte path)
---
1. Prologue: compute ``rope_delta`` and switch rope geometry for EXTRA tiles.
2. ``s2_qk_rope_regs_mg_glm``: add keyword-only ``base_delta: Int64 = Int64(0)``
   and add it to ``rope_base`` in both geometry branches.
3. Both ``s2_qk_rope_regs_mg_glm`` call sites: forward ``base_delta=rope_delta``.

Kept as a standalone mod (not an edit of the shipped source) so the fix is
re-applied on every build and survives an upstream ``port-sparkinfer-mla``
source refresh.  Every anchor is asserted to appear exactly the expected number
of times, so a source drift fails loudly instead of silently dropping the fix.

Idempotent.  Run against the sparkinfer ``_shared/mla/prefill_mg.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

DEFAULT = Path(
    "/usr/local/lib/python3.12/dist-packages/sparkinfer/"
    "attention/_shared/mla/prefill_mg.py"
)

MARKER = "# SPARKINFER_ROPE_DELTA_FIX\n"

PROLOGUE_OLD = (
    "                # MAIN rope geometry used by the non-dual FP8 / GLM arms.\n"
    "                rope_cache = kv_cache_u8\n"
    "                rope_pbs = Int32(self.page_block_size)\n"
    "                rope_stride = stride_kv_block\n"
)
PROLOGUE_NEW = (
    PROLOGUE_OLD
    + "                # DSV4 dual-cache EXTRA tiles: re-point the rope operand at the\n"
    "                # extra cache via a scalar byte delta (see SPARKINFER_ROPE_DELTA_FIX).\n"
    "                rope_delta = Int64(0)\n"
    "                if cutlass.const_expr(has_extra):\n"
    "                    if ci >= num_main_tiles:\n"
    "                        rope_pbs = Int32(self.pbs_extra)\n"
    "                        rope_stride = stride_extra_kv_block\n"
    "                        rope_delta = get_ptr_as_int64(\n"
    "                            extra_kv_cache_u8, Int64(0)\n"
    "                        ) - get_ptr_as_int64(kv_cache_u8, Int64(0))\n"
)

SIG_OLD = (
    "    scale_format: cutlass.Constexpr = 1,\n"
    "    fp8_rope: cutlass.Constexpr = False,\n"
    "):\n"
    '    """GLM MG QK-RoPE. Mirrors ``s2_qk_rope_regs_mg_dsv4`` (registerized Q-rope A,\n'
)
SIG_NEW = (
    "    scale_format: cutlass.Constexpr = 1,\n"
    "    fp8_rope: cutlass.Constexpr = False,\n"
    "    base_delta: Int64 = Int64(0),\n"
    "):\n"
    '    """GLM MG QK-RoPE. Mirrors ``s2_qk_rope_regs_mg_dsv4`` (registerized Q-rope A,\n'
)

BODY_OLD = (
    "    if cutlass.const_expr(scale_format == 2):\n"
    "        rope_base = _nvfp4_rope_base_off(\n"
    "            idx,\n"
    "            page_block_size,\n"
    "            stride_kv_block,\n"
    "            fp8_rope=fp8_rope,\n"
    "        )\n"
    "    else:\n"
    "        rope_base = _glm_rope_base_off(idx, page_block_size, stride_kv_block)\n"
)
BODY_NEW = (
    "    if cutlass.const_expr(scale_format == 2):\n"
    "        rope_base = _nvfp4_rope_base_off(\n"
    "            idx,\n"
    "            page_block_size,\n"
    "            stride_kv_block,\n"
    "            fp8_rope=fp8_rope,\n"
    "        ) + base_delta\n"
    "    else:\n"
    "        rope_base = _glm_rope_base_off(idx, page_block_size, stride_kv_block) + base_delta\n"
)

# The two call sites are textually identical except for their indentation.
CALL20_OLD = (
    "                    qk0, qk1 = s2_qk_rope_regs_mg_glm(\n"
    "                        qk0,\n"
    "                        qk1,\n"
    "                        q_rope_regs0,\n"
    "                        q_rope_regs1,\n"
    "                        rope_cache,\n"
    "                        index_base_ptr,\n"
    "                        warp_first_cand,\n"
    "                        lane,\n"
    "                        rope_pbs,\n"
    "                        rope_stride,\n"
    "                        d_rope=t.d_rope,\n"
    "                        n_hg=n_hg,\n"
    "                        valid_hpb=self.valid_hpb,\n"
    "                        scale_format=t.scale_format,\n"
    "                        fp8_rope=t.fp8_rope,\n"
    "                    )\n"
)
CALL20_NEW = CALL20_OLD.replace(
    "                        fp8_rope=t.fp8_rope,\n",
    "                        fp8_rope=t.fp8_rope,\n                        base_delta=rope_delta,\n",
)

CALL24_OLD = (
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
    "                        )\n"
)
CALL24_NEW = CALL24_OLD.replace(
    "                            fp8_rope=t.fp8_rope,\n",
    "                            fp8_rope=t.fp8_rope,\n                            base_delta=rope_delta,\n",
)

# (name, old, new, expected_count)
REPLACEMENTS = [
    ("prologue", PROLOGUE_OLD, PROLOGUE_NEW, 1),
    ("helper-signature", SIG_OLD, SIG_NEW, 1),
    ("helper-body", BODY_OLD, BODY_NEW, 1),
    ("call-site-20", CALL20_OLD, CALL20_NEW, 1),
    ("call-site-24", CALL24_OLD, CALL24_NEW, 1),
]


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    src = path.read_text()

    if MARKER in src:
        print("  [skip] already patched")
        return 0

    for name, old, new, want in REPLACEMENTS:
        got = src.count(old)
        if got != want:
            print(
                f"  [error] {name}: anchor count {got} != {want}",
                file=sys.stderr,
            )
            print(f"  anchor head: {old.splitlines()[0]!r}", file=sys.stderr)
            return 2
        src = src.replace(old, new)
        print(f"  [patch] {name} ({want} site(s))")

    # Post-verify: each replacement is present the expected number of times and
    # no non-prefix stale anchor remains (the prologue old block is a prefix of
    # its new block, so only check anchors that are not embedded in their new
    # text).  Plus every fix element is present.
    for name, old, new, want in REPLACEMENTS:
        if new not in old and src.count(new) != want:
            print(f"  [error] {name}: new block count {src.count(new)} != {want}",
                  file=sys.stderr)
            return 3
        if old not in new and old in src:
            print(f"  [error] {name}: stale anchor still present", file=sys.stderr)
            return 3
    checks = {
        "rope_delta init": src.count("rope_delta = Int64(0)") == 1,
        "base_delta param": src.count("base_delta: Int64 = Int64(0),") == 1,
        "base_delta applied": src.count("+ base_delta") == 2,
        "base_delta forwarded": src.count("base_delta=rope_delta,") == 2,
    }
    for label, ok in checks.items():
        if not ok:
            print(f"  [error] post-verify failed: {label}", file=sys.stderr)
            return 3

    path.write_text(MARKER + src)
    print(f"  [done] patched {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
