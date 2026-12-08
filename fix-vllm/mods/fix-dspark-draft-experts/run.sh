#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Give the DSpark draft model its own (smaller) routed-expert count.
#
# The draft checkpoints (dspark-draft-k96/k64/k160) have far fewer routed
# experts than the target (96/64/160 vs 256).  DSparkDeepseekV4Model builds
# its decoder layers with the target's config, so DeepseekV4MoE defaults to
# 256 experts and weight loading fails with:
#   AssertionError: Attempted to load weight (torch.Size([96]))
#                   into parameter (torch.Size([256]))
#
# This mod threads an optional n_routed_experts through DeepseekV4DecoderLayer
# and has the dspark model pass the draft's own count.
set -euo pipefail

PREFIX="[fix-dspark-draft-experts]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-$DEFAULT_PYTHON_ROOT}}"
PATCHER="$MOD_DIR/patch_dspark.py"

if ! python3 -c "import vllm" 2>/dev/null; then
    echo "$PREFIX vLLM not installed - nothing to patch" >&2
    exit 1
fi

echo "=== DSpark draft-experts mod ==="

python3 "$PATCHER" "$PYTHON_ROOT"

echo "$PREFIX OK: draft models use their own expert count."
echo "=== OK ==="
