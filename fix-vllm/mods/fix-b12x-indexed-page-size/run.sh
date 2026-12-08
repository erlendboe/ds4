#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Patch the B12x indexed_page_size computation to use the actual MLA cache
# block size instead of the reduced cache_config.block_size.
set -euo pipefail

PREFIX="[fix-b12x-indexed-page-size]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-$DEFAULT_PYTHON_ROOT}}"
PATCHER="$MOD_DIR/patch_b12x.py"

if ! python3 -c "import vllm" 2>/dev/null; then
    echo "$PREFIX vLLM not installed - nothing to patch" >&2
    exit 1
fi

echo "=== B12x indexed page size mod ==="

python3 "$PATCHER" "$PYTHON_ROOT"

echo "$PREFIX OK: indexed_page_size now uses the MLA cache block size."
echo "=== OK ==="
