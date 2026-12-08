#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Patch vLLM's InstantTensor order check to use InstantTensor metadata order.
set -euo pipefail

PREFIX="[fix-instanttensor-order-check]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-$DEFAULT_PYTHON_ROOT}}"
PATCHER="$MOD_DIR/patch_weight_utils.py"

if ! python3 -c "import vllm" 2>/dev/null; then
    echo "$PREFIX vLLM not installed - nothing to patch" >&2
    exit 1
fi

echo "=== InstantTensor order-check mod ==="

python3 "$PATCHER" "$PYTHON_ROOT"

echo "$PREFIX OK: weight_utils.py uses InstantTensor metadata order."
echo "=== OK ==="
