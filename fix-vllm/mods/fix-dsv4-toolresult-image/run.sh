#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Render images inside tool results as the DeepSeek image placeholder.
#
# The DeepSeek-V4 encoder labels every non-text tool-result block
# "[Unsupported <type>]", so an image returned by a tool (e.g. opencode's
# read tool) reaches the model as the literal text "[Unsupported image_url]".
# The multimodal tracker already collects the image; this mod emits the
# <｜deepseek_image｜> placeholder for it so the processor can expand it.
set -euo pipefail

PREFIX="[fix-dsv4-toolresult-image]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-$DEFAULT_PYTHON_ROOT}}"
PATCHER="$MOD_DIR/patch_encoding.py"

if ! python3 -c "import vllm" 2>/dev/null; then
    echo "$PREFIX vLLM not installed - nothing to patch" >&2
    exit 1
fi

echo "=== DSV4 tool-result image mod ==="

python3 "$PATCHER" "$PYTHON_ROOT/vllm/tokenizers/deepseek_v4_encoding.py"

echo "$PREFIX OK: tool-result images use the image placeholder."
echo "=== OK ==="
