#!/usr/bin/env python3
"""Disable the per-token [DBG-*] diagnostic prints in the running vLLM tree.

The [DBG-*] prints are gated by ``if not torch.cuda.is_current_stream_capturing():``
and do several GPU->CPU ``.item()`` syncs per layer per token. In eager mode
(no cudagraphs) they run on every token and dominate decode time. They are pure
diagnostics; disabling them is safe for benchmarking/production.

Only the print blocks whose message starts with ``[DBG-`` are touched; the
``[diag-*]`` prints and the functional ``is_current_stream_capturing`` checks in
the writer are left alone.

Idempotent. Run with the vLLM package dir as argv[1].
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

DEFAULT = Path("/usr/local/lib/python3.12/dist-packages/vllm")

MARKER = "# [silence-dbg]"
COND = "if not torch.cuda.is_current_stream_capturing():"

# Files with the [DBG-*] prints.
TARGETS = [
    "models/deepseek_v4/attention.py",
    "models/deepseek_v4/compressor.py",
    "models/deepseek_v4/common/ops/fused_compress_quant_cache.py",
]


def disable(path: Path) -> int:
    src = path.read_text()
    if MARKER in src:
        return 0
    lines = src.splitlines(keepends=True)
    n = 0
    # Walk each line; when we see a [DBG- print within the next ~6 lines after
    # a bare COND line, mark that COND line as disabled.
    for i, line in enumerate(lines):
        if line.strip() != COND:
            continue
        window = "".join(lines[i + 1 : i + 7])
        if "[DBG-" in window and "print(" in window:
            indent = line[: len(line) - len(line.lstrip())]
            lines[i] = f"{indent}if False:  {MARKER}\n"
            n += 1
    if n:
        path.write_text("".join(lines))
    return n


def main() -> int:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    total = 0
    for rel in TARGETS:
        p = base / rel
        if not p.exists():
            print(f"missing: {p}", file=sys.stderr)
            continue
        n = disable(p)
        print(f"{p}: disabled {n} [DBG-] block(s)")
        total += n
    print(f"total disabled: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
