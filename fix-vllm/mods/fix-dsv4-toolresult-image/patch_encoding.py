#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Render images inside tool results as the DeepSeek image placeholder.

The DeepSeek-V4 chat encoder turns a tool message's content list into text and
labels every non-text block ``[Unsupported <type>]``. The multimodal item
tracker *does* collect an ``image_url``/``image`` block inside a tool result,
but the encoder never emits the ``<​｜deepseek_image｜>`` placeholder for it, so
the processor sees an image with nowhere to expand it and the model only ever
receives the literal text ``[Unsupported image_url]``.

Fix: emit IMAGE_PLACEHOLDER for image blocks inside a tool result, exactly as
the user-content path already does.
"""
import sys
from pathlib import Path

DEFAULT_PATH = (
    "/usr/local/lib/python3.12/dist-packages/vllm/tokenizers/"
    "deepseek_v4_encoding.py"
)
MARKER = "# fix-dsv4-toolresult-image"

OLD = """                        for b in tool_content:
                            if b.get("type") == "text":
                                text_parts.append(b.get("text", ""))
                            else:
                                text_parts.append(f"[Unsupported {b.get('type')}]")
"""
NEW = """                        for b in tool_content:
                            if b.get("type") == "text":
                                text_parts.append(b.get("text", ""))
                            elif b.get("type") in ("image", "image_url"):  # fix-dsv4-toolresult-image
                                text_parts.append(IMAGE_PLACEHOLDER)
                            else:
                                text_parts.append(f"[Unsupported {b.get('type')}]")
"""


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_PATH)
    if not path.exists():
        print(f"  [error] not found: {path}", file=sys.stderr)
        return 1
    text = path.read_text()
    if MARKER in text:
        print("  [skip] already patched")
        return 0
    n = text.count(OLD)
    if n != 1:
        print(f"  [error] anchor count {n} != 1", file=sys.stderr)
        return 1
    text = text.replace(OLD, NEW, 1)
    path.write_text(text)
    print("  [patch] tool-result image blocks now emit IMAGE_PLACEHOLDER")
    return 0


if __name__ == "__main__":
    sys.exit(main())
