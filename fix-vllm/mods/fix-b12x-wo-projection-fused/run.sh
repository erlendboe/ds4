#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Route the B12x WO projection through the fused functional op.
#
# Symptom this fixes: with --attention-backend B12X_MLA_SPARSE + nvfp4_ds_mla on
# the Kalibrated Vision Exp (mixed-K) model, layer 0's attention turns a finite
# input (x_before_attn absmax ~0.1) into an all-NaN output (x_after_attn all NaN),
# so the served text is garbage. The NaN originates in the WO output projection.
#
# Root cause: the new vLLM's "prepared" WO-projection path
# (module.bind_inv_rope + module.run_inv_rope in _run_b12x_wo_projection) splits
# the inverse-RoPE WO chain into a standalone "ordinary" WO-A GEMM + separate
# fused WO-B GEMM + an as_strided output view. The working dsvision-spark overlay
# instead runs the whole chain in one fused custom op
# (wo_projection_inv_rope_mxfp8 -> torch.ops.b12x.wo_projection_inv_rope_mxfp8_fused)
# and produces correct output. This mod makes the new vLLM use the fused op.
#
# Python-only source edit; no recompile. Idempotent.
set -euo pipefail

PREFIX="[fix-b12x-wo-projection-fused]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-$DEFAULT_PYTHON_ROOT}}"
PATCHER="$MOD_DIR/patch_b12x.py"

if ! python3 -c "import vllm" 2>/dev/null; then
    echo "$PREFIX vLLM not installed - nothing to patch" >&2
    exit 1
fi

echo "=== B12x WO projection fused-op mod ==="

python3 "$PATCHER" "$PYTHON_ROOT"

echo "$PREFIX OK: WO projection now uses the fused functional op."
echo "=== OK ==="
