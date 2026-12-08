#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Patch installed instanttensor/_impl.py to expose _determine_buffer_size.

vLLM's instanttensor_weights_iterator (weight_utils.py) requires a
`_determine_buffer_size` method on the `safe_open` handle. The released
InstantTensor (0.2.2) does not provide it, so we add a thin method that
delegates to the existing `_finalize_buffer_size`.
"""
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/usr/local/lib/python3.12/dist-packages")


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    target = root / "instanttensor" / "_impl.py"
    if not target.exists():
        print(f"instanttensor/_impl.py not found at {target}", file=sys.stderr)
        return 1

    text = target.read_text()

    if "def _determine_buffer_size" in text:
        print("_determine_buffer_size already present - skipping")
        return 0

    marker = "    def _read_metadata(self):"
    if marker not in text:
        print(f"anchor '{marker}' not found", file=sys.stderr)
        return 1

    method = (
        "    def _determine_buffer_size(self, buffer_size=None):\n"
        "        self._finalize_buffer_size(buffer_size)\n"
        "\n"
    )
    text = text.replace(marker, method + marker, 1)

    target.write_text(text)
    print("Added _determine_buffer_size to safe_open")

    # Clear bytecode caches so the patched source is used.
    for pyc in root.joinpath("instanttensor").glob("__pycache__/*"):
        pyc.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
