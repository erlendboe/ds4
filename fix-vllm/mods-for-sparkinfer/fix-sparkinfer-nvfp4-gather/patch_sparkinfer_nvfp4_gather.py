#!/usr/bin/env python3
"""Route the DSV4 NVFP4 (432-byte) dual-cache prefill gather through the
NVFP4-aware GLM gather inside SparkInfer's prefill_mg.py.

Bug: in the ``has_extra`` (DSV4 dual-cache) streaming-prefetch loop the MAIN and
EXTRA gathers call ``io_issue_gather_dsv4_nope`` unconditionally.  That helper
hardcodes the FP8 geometry (576/448), so the 432-byte NVFP4 records are read at
the wrong per-token stride -> ``nan`` prefill output on the true-432 path.  The
non-dual arm already routes ``is_glm or is_nvfp4`` to ``io_issue_gather_glm_mg``;
this applies the same routing to the two ``has_extra`` gathers.

SparkInfer twin of ``fix-nvfp4-prefill-gather`` (which patches FlashInfer's b12x
prefill_mg.py).  Kept as a standalone mod so it is re-applied on every build and
survives a port-sparkinfer-mla source refresh; a source drift fails loudly.

Idempotent.  Run against the sparkinfer ``_shared/mla/prefill_mg.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

DEFAULT = Path(
    "/usr/local/lib/python3.12/dist-packages/sparkinfer/"
    "attention/_shared/mla/prefill_mg.py"
)

MARKER = "# SPARKINFER_NVFP4_GATHER_FIX\n"

REPLACEMENTS = [
    ("extra-gather", '                            io_issue_gather_dsv4_nope(\n                                extra_kv_cache_u8,\n                                extra_row,\n                                kv_fp8_addr + buf * kv_fp8_buf,\n                                kv_sc_addr + buf * kv_sc_buf,\n                                mbar_base + buf,\n                                g_start,\n                                g_end,\n                                Int32(self.pbs_extra),\n                                stride_extra_kv_block,\n                                io_lane,\n                                kv_l2_policy,\n                                bi=t.bi,\n                                kv_smem_stride=L.kv_smem_stride,\n                                io_threads=_PREFILL_IO_THREADS,\n                            )\n', '                            if cutlass.const_expr(is_nvfp4):\n                                io_issue_gather_glm_mg(\n                                    extra_kv_cache_u8,\n                                    extra_row,\n                                    kv_fp8_addr + buf * kv_fp8_buf,\n                                    mbar_base + buf,\n                                    g_start,\n                                    g_end,\n                                    Int32(self.pbs_extra),\n                                    stride_extra_kv_block,\n                                    io_lane,\n                                    kv_l2_policy,\n                                    bi=t.bi,\n                                    kv_smem_stride=L.kv_smem_stride,\n                                    io_threads=_PREFILL_IO_THREADS,\n                                    scale_format=t.scale_format,\n                                    fp8_rope=t.fp8_rope,\n                                    per_token_latent_scale=t.latent_scale_per_token,\n                                    kv_sc_dst_addr=kv_sc_addr + buf * kv_sc_buf,\n                                )\n                            else:\n                                io_issue_gather_dsv4_nope(\n                                    extra_kv_cache_u8,\n                                    extra_row,\n                                    kv_fp8_addr + buf * kv_fp8_buf,\n                                    kv_sc_addr + buf * kv_sc_buf,\n                                    mbar_base + buf,\n                                    g_start,\n                                    g_end,\n                                    Int32(self.pbs_extra),\n                                    stride_extra_kv_block,\n                                    io_lane,\n                                    kv_l2_policy,\n                                    bi=t.bi,\n                                    kv_smem_stride=L.kv_smem_stride,\n                                    io_threads=_PREFILL_IO_THREADS,\n                                )\n', 1),
    ("main-gather", '                            if g_end > section_len:\n                                g_end = section_len\n                            io_issue_gather_dsv4_nope(\n                                kv_cache_u8,\n                                topk_row,\n                                kv_fp8_addr + buf * kv_fp8_buf,\n                                kv_sc_addr + buf * kv_sc_buf,\n                                mbar_base + buf,\n                                g_start,\n                                g_end,\n                                Int32(self.page_block_size),\n                                stride_kv_block,\n                                io_lane,\n                                kv_l2_policy,\n                                bi=t.bi,\n                                kv_smem_stride=L.kv_smem_stride,\n                                io_threads=_PREFILL_IO_THREADS,\n                            )\n', '                            if g_end > section_len:\n                                g_end = section_len\n                            if cutlass.const_expr(is_nvfp4):\n                                io_issue_gather_glm_mg(\n                                    kv_cache_u8,\n                                    topk_row,\n                                    kv_fp8_addr + buf * kv_fp8_buf,\n                                    mbar_base + buf,\n                                    g_start,\n                                    g_end,\n                                    Int32(self.page_block_size),\n                                    stride_kv_block,\n                                    io_lane,\n                                    kv_l2_policy,\n                                    bi=t.bi,\n                                    kv_smem_stride=L.kv_smem_stride,\n                                    io_threads=_PREFILL_IO_THREADS,\n                                    scale_format=t.scale_format,\n                                    fp8_rope=t.fp8_rope,\n                                    per_token_latent_scale=t.latent_scale_per_token,\n                                    kv_sc_dst_addr=kv_sc_addr + buf * kv_sc_buf,\n                                )\n                            else:\n                                io_issue_gather_dsv4_nope(\n                                    kv_cache_u8,\n                                    topk_row,\n                                    kv_fp8_addr + buf * kv_fp8_buf,\n                                    kv_sc_addr + buf * kv_sc_buf,\n                                    mbar_base + buf,\n                                    g_start,\n                                    g_end,\n                                    Int32(self.page_block_size),\n                                    stride_kv_block,\n                                    io_lane,\n                                    kv_l2_policy,\n                                    bi=t.bi,\n                                    kv_smem_stride=L.kv_smem_stride,\n                                    io_threads=_PREFILL_IO_THREADS,\n                                )\n', 1),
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
            print(f"  [error] {name}: anchor count {got} != {want}", file=sys.stderr)
            print(f"  anchor head: {old.splitlines()[0]!r}", file=sys.stderr)
            return 2
        src = src.replace(old, new)
        print(f"  [patch] {name} ({want} site(s))")
    for name, old, new, _w in REPLACEMENTS:
        if new not in src:
            print(f"  [error] {name}: new block missing", file=sys.stderr)
            return 3
        if old in src:
            print(f"  [error] {name}: stale anchor remains", file=sys.stderr)
            return 3
    path.write_text(MARKER + src)
    print(f"  [done] patched {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
