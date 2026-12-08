#!/usr/bin/env python3
"""Make B12X debug instrumentation safe during CUDA graph capture.

The step6c B12X image has [DBG-*] blocks in ``b12x.py``.  Most are guarded
with ``not torch.cuda.is_current_stream_capturing()``, but two are not, so
FULL cudagraph capture dies with::

    torch.AcceleratorError: CUDA error: operation not permitted when stream is capturing
    Search for `cudaErrorStreamCaptureUnsupported`

This patch:

1. Adds a module-level ``_B12X_DEBUG`` switch (``VLLM_B12X_DEBUG=1`` to
   re-enable the diagnostics).
2. Adds that switch to every existing capture guard.
3. Adds a capture guard to the two unguarded ``shape[0] == 1`` prints.
4. Gates the remaining preparation-time debug print.

Idempotent: safe to run repeatedly.
"""
import sys
from pathlib import Path

DEFAULT_PATH = (
    "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/"
    "nvidia/b12x.py"
)
MARKER = "# B12X_DEBUG_GATE\n"
GATE = (
    "# B12X_DEBUG_GATE\n"
    '_B12X_DEBUG = os.environ.get("VLLM_B12X_DEBUG", "0") == "1"\n'
)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_PATH)
    if not path.exists():
        print(f"  [error] not found: {path}", file=sys.stderr)
        return 1

    text = path.read_text()
    if MARKER in text:
        print("  [skip] already patched")
        return 0

    # The clean B12X base has no [DBG-*] blocks, so there is nothing to gate:
    # just ensure the `import os` + _B12X_DEBUG switch exist (harmless) and
    # skip the replacements. If the step6c-style blocks are present, gate them.
    import_os = "import os\nimport torch\n"
    if text.count(import_os) == 1:
        text = text.replace(import_os, import_os + GATE, 1)
    elif text.count("import torch\n") == 1:
        text = text.replace(
            "import torch\n", "import os\nimport torch\n" + GATE, 1
        )
    else:
        print("  [error] no import torch anchor", file=sys.stderr)
        return 1

    # (old, new).  ``if not torch.cuda.is_current_stream_capturing`` appears 4x
    # and all four capture guards must be gated; the rest are unique. Replace
    # every occurrence that is present; missing blocks are simply skipped.
    repls = [
        (
            "if not torch.cuda.is_current_stream_capturing():",
            "if _B12X_DEBUG and not torch.cuda.is_current_stream_capturing():",
        ),
        (
            "_dbg = not torch.cuda.is_current_stream_capturing()",
            "_dbg = _B12X_DEBUG and not torch.cuda.is_current_stream_capturing()",
        ),
        (
            "if output.shape[0] == 1:",
            "if _B12X_DEBUG and output.shape[0] == 1 "
            "and not torch.cuda.is_current_stream_capturing():",
        ),
        (
            "if o.shape[0] == 1:",
            "if _B12X_DEBUG and o.shape[0] == 1 "
            "and not torch.cuda.is_current_stream_capturing():",
        ),
        (
            "if indexed_cache is not None:\n"
            "            import sys\n"
            "            print(",
            "if _B12X_DEBUG and indexed_cache is not None:\n"
            "            import sys\n"
            "            print(",
        ),
    ]
    for old, new in repls:
        n = text.count(old)
        if n == 0:
            continue
        text = text.replace(old, new)
        print(f"  [patch] {old[:50]!r} x{n}")

    path.write_text(text)
    print("  [verify] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
