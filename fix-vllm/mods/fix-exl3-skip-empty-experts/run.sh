#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Skip empty MoE experts in EXL3 process_weights_after_loading.
set -euo pipefail

PREFIX="[fix-exl3-skip-empty-experts]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-$DEFAULT_PYTHON_ROOT}}"
PATCHER="$MOD_DIR/patch_exl3.py"

if ! python3 -c "import vllm" 2>/dev/null; then
    echo "$PREFIX vLLM not installed - nothing to patch" >&2
    exit 1
fi

echo "=== EXL3 skip-empty-experts mod ==="

python3 "$PATCHER" "$PYTHON_ROOT"

echo "$PREFIX OK: empty MoE expert slots are skipped."
echo "=== OK ==="
