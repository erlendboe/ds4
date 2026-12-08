#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Initialize EXL3 MoE codebook markers so empty experts pass the check.
set -euo pipefail

PREFIX="[fix-exl3-empty-moe-markers]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-$DEFAULT_PYTHON_ROOT}}"
PATCHER="$MOD_DIR/patch_exl3.py"

if ! python3 -c "import vllm" 2>/dev/null; then
    echo "$PREFIX vLLM not installed - nothing to patch" >&2
    exit 1
fi

echo "=== EXL3 empty-MoE markers mod ==="

python3 "$PATCHER" "$PYTHON_ROOT"

echo "$PREFIX OK: empty MoE experts carry a default codebook marker."
echo "=== OK ==="
