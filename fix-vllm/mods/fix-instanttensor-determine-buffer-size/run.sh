#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Add the missing _determine_buffer_size method to the installed InstantTensor.
set -euo pipefail

PREFIX="[fix-instanttensor-determine-buffer-size]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-$DEFAULT_PYTHON_ROOT}}"
PATCHER="$MOD_DIR/patch_instanttensor.py"

if ! python3 -c "import instanttensor" 2>/dev/null; then
    echo "$PREFIX instanttensor not installed - nothing to patch" >&2
    exit 1
fi

echo "=== InstantTensor _determine_buffer_size mod ==="

python3 "$PATCHER" "$PYTHON_ROOT"

echo "$PREFIX OK: instanttensor now exposes _determine_buffer_size."
echo "=== OK ==="
