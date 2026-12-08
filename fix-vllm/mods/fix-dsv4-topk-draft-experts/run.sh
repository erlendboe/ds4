#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Route draft (64/96/160-expert) MoE top-k through the general Triton kernel.
#
# The native CUDA topkGatingSoftplusSqrtKernelLauncher only supports a fixed
# set of expert counts and aborts with "Unsupported expert number: 96" for the
# DSpark draft checkpoints. The Triton dsv4_topk kernel handles any count.
set -euo pipefail

PREFIX="[fix-dsv4-topk-draft-experts]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-$DEFAULT_PYTHON_ROOT}}"
PATCHER="$MOD_DIR/patch_topk.py"

if ! python3 -c "import vllm" 2>/dev/null; then
    echo "$PREFIX vLLM not installed - nothing to patch" >&2
    exit 1
fi

echo "=== DSV4 topk draft-experts mod ==="

python3 "$PATCHER" "$PYTHON_ROOT/vllm/model_executor/layers/fused_moe/router/dsv4_topk.py"

echo "$PREFIX OK: draft expert counts use the Triton top-k kernel."
echo "=== OK ==="
