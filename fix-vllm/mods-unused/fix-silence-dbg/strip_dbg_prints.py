#!/usr/bin/env python3
"""Remove ``[DBG...]`` diagnostic print() calls from the vLLM and FlashInfer
DeepSeek-V4 trees.

The base image has ``[DBG]`` prints in many hot paths (compressor, fused
compress, model forward, b12x MLA, FlashInfer MLA prefill). They flood stderr
during priming and eager runs. This strips them all at build time.

AST-based so it is robust to multi-line f-strings and different gating
structures. Only standalone ``print(...)`` statements whose first argument is a
string/f-string starting with ``[DBG`` are replaced with ``pass``. Files are
discovered dynamically under the two roots, so new prints are caught too.

Idempotent. The ``[diag-*]`` prints added by diagnostic mods are NOT touched
(they are gated by ``VLLM_DIAG_*`` env vars and silent in production).
"""
from __future__ import annotations

import ast
import pathlib
import sys

MARKER = "[strip-dbg-prints]"
PREFIX = "[DBG"

ROOTS = [
    "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4",
    "/usr/local/lib/python3.12/dist-packages/flashinfer/experimental/b12x",
]


def _first_str(node: ast.AST) -> str | None:
    """Return the leading literal string of a print() first argument."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                return v.value
            break
        return None
    if isinstance(node, ast.BinOp):
        return _first_str(node.left)
    if isinstance(node, ast.IfExp):
        return _first_str(node.body)
    return None


def _find_prints(src: str) -> list[tuple[int, int]]:
    """Return (start, end) absolute char offsets of [DBG print statements."""
    tree = ast.parse(src)
    starts = [0]
    for ln in src.splitlines(keepends=True):
        starts.append(starts[-1] + len(ln))

    def off(lineno: int, col: int) -> int:
        return starts[lineno - 1] + col

    hits: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Expr):
            continue
        call = node.value
        if not isinstance(call, ast.Call):
            continue
        if not (isinstance(call.func, ast.Name) and call.func.id == "print"):
            continue
        if not call.args:
            continue
        s = _first_str(call.args[0])
        if s is not None and s.startswith(PREFIX):
            hits.append((off(node.lineno, node.col_offset),
                         off(node.end_lineno, node.end_col_offset)))
    return hits


def _iter_targets():
    for root in ROOTS:
        rp = pathlib.Path(root)
        if not rp.exists():
            continue
        for p in rp.rglob("*.py"):
            try:
                if PREFIX in p.read_text():
                    yield p
            except Exception:
                pass


def strip(path: pathlib.Path) -> int:
    src = path.read_text()
    if MARKER in src:
        return 0
    hits = _find_prints(src)
    if not hits:
        return 0
    for start, end in sorted(hits, reverse=True):
        src = src[:start] + "pass" + src[end:]
    src = "# " + MARKER + "\n" + src
    compile(src, str(path), "exec")  # validate syntax
    path.write_text(src)
    return len(hits)


def main() -> int:
    total = 0
    for p in _iter_targets():
        n = strip(p)
        if n:
            print(f"stripped {n} [DBG] print(s) from {p}")
            total += n
    print(f"total stripped: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
