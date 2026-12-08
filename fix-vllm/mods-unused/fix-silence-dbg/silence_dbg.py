#!/usr/bin/env python3
"""Remove the baked-in b12x debug prints so server startup is not flooded.

The image has [DBG] cache_block_stride and [DBG-prep] prints in hot paths
(FlashInfer b12x). They flood stderr (17k+ lines during priming) and can make
the cluster health check fail. These prints are pure diagnostics; removing them
is safe (the functional is_current_stream_capturing checks are left alone).

Idempotent. Run with no args (uses the installed paths).
"""
from __future__ import annotations

import pathlib
import sys

MARKER = "_B12X_DBG_SILENCED"

TARGETS = [
    "/usr/local/lib/python3.12/dist-packages/flashinfer/experimental/b12x/attention/_shared/mla/kernel.py",
    "/usr/local/lib/python3.12/dist-packages/flashinfer/experimental/b12x/attention/_shared/mla/prefill_mg.py",
    "/usr/local/lib/python3.12/dist-packages/flashinfer/experimental/b12x/attention/compressed_sparse_mla/_preparation.py",
]

# Exact print blocks to delete. ``sys`` is only used by these prints in each
# file, so the ``import sys`` line is removed with the block.
BLOCK_CACHE_STRIDE = '''        import sys
        print(
            f"[DBG] cache_block_stride: page_size={page_size} "
            f"expected={expected} stride={stride} ndim={cache.ndim} "
            f"shape={tuple(cache.shape)} s0={int(cache.stride(0)) if cache.ndim>=2 else None}",
            file=sys.stderr,
        )
'''
REPL_CACHE_STRIDE = '''        # [silence-dbg] cache_block_stride print removed
'''

BLOCK_PREP = '''    import sys
    print(
        f"[DBG-prep] cache_format={query.cache_format!r} "
        f"swa_cache_shape={tuple(query.swa_cache_shape)} "
        f"swa_page_size={int(query.swa_page_size)} "
        f"nvfp4_dsv4={bool(int(query.swa_cache_shape[1]) == int(query.swa_page_size) * 432)}",
        file=sys.stderr,
    )
'''
REPL_PREP = '''    # [silence-dbg] DBG-prep print removed
'''

# Applied to every target; each file matches at most one block.
BLOCKS = [
    (BLOCK_CACHE_STRIDE, REPL_CACHE_STRIDE),
    (BLOCK_PREP, REPL_PREP),
]


def main() -> int:
    for target in TARGETS:
        p = pathlib.Path(target)
        if not p.exists():
            print(f"skip missing {p}", file=sys.stderr)
            continue
        s = p.read_text()
        if MARKER in s:
            print(f"already patched {p}")
            continue
        n = 0
        for old, new in BLOCKS:
            if old in s:
                s = s.replace(old, new)
                n += 1
        if n == 0:
            print(f"no block matched in {p}", file=sys.stderr)
            continue
        s = "# " + MARKER + "\n" + s
        p.write_text(s)
        print(f"patched {p} ({n} block(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
