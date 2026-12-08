#!/usr/bin/env python3
"""Remove the dead ``[DBG-comp]`` cache-read block that crashes on concurrent
requests.

``fix-silence-dbg`` strips the ``[DBG]`` print statements but leaves the code
that computes their arguments. In ``fused_compress_quant_cache.py`` that
computation is::

    s0 = valid[0]
    rec = kv_cache[0, s0, :].float()

``s0`` is the *index* of the first valid slot inside ``sm[:8]`` (0..7), not the
slot value, and the record is not at ``kv_cache[0, s0]``. With two concurrent
requests the first valid slot often sits at index 2 while
``kv_cache.shape[1]`` is 2, so this raises::

    IndexError: index 2 is out of bounds for dimension 1 with size 2

The whole block is diagnostic-only and its print is already stripped, so remove
it. Handles both the original form (with the ``print``) and the already-stripped
form (``pass``) by removing every line of the block. Idempotent.
"""
from __future__ import annotations

import sys
from pathlib import Path

DEFAULT = (
    "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/"
    "common/ops/fused_compress_quant_cache.py"
)
MARKER = "[fix-dbg-dump-compute]"
ANCHOR = "    if head_dim == 512 and use_fp4_cache and num_actual > 0:\n"


def remove_block(text: str) -> str:
    idx = text.index(ANCHOR)
    start = text.rfind("\n", 0, idx) + 1
    i = idx + len(ANCHOR)
    while i < len(text):
        nl = text.find("\n", i)
        if nl == -1:
            nl = len(text)
        line = text[i:nl]
        if line.strip() and (len(line) - len(line.lstrip(" "))) <= 4:
            break
        i = nl + 1
    replacement = (
        "    pass  # " + MARKER + " removed dead [DBG-comp] cache read\n"
    )
    return text[:start] + replacement + text[i:]


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
    if not path.exists():
        print(f"[fix-dbg-dump-compute] not found: {path}", file=sys.stderr)
        return 1
    text = path.read_text()
    if MARKER in text:
        print("[fix-dbg-dump-compute] already patched")
        return 0
    n = text.count(ANCHOR)
    if n == 0:
        # The [DBG-comp] block is not present (clean base has no DBG prints):
        # nothing to remove.
        print("[fix-dbg-dump-compute] no [DBG-comp] block - nothing to remove")
        return 0
    if n != 1:
        print(f"[fix-dbg-dump-compute] anchor count {n} != 1", file=sys.stderr)
        return 1
    path.write_text(remove_block(text))
    print("[fix-dbg-dump-compute] removed dead [DBG-comp] cache read")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
