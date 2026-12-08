#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Restore the VLLM_USE_B12X_MHC env gate in the B12X model.
#
# The older sparkinfer B12X server gated the B12xMHCResidual path with
# envs.VLLM_USE_B12X_MHC (default off), so its model loaded ~83.6 GiB.
# The newer B12X vLLM creates the MHC unconditionally, so the recipe's
# VLLM_USE_B12X_MHC value is ignored ("Unknown vLLM environment variable").
# The MHC adds a large hc_ffn_fn_bf16 copy per layer and pushes the unified
# memory load over the limit. Re-gate it so VLLM_USE_B12X_MHC=0 disables it.
set -euo pipefail
PREFIX="[fix-b12x-mhc-env-gate]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VLLM_DIR=""
for cand in \
    "${VLLM_SITE_PACKAGES:-/nonexistent}/vllm" \
    /usr/local/lib/python3.12/dist-packages/vllm \
    /usr/lib/python3/dist-packages/vllm; do
    if [[ -d "$cand" ]]; then VLLM_DIR="$cand"; break; fi
done
if [[ -z "$VLLM_DIR" ]]; then
    echo "$PREFIX ERROR: vLLM package not found" >&2
    exit 1
fi
TARGET="$VLLM_DIR/models/deepseek_v4/nvidia/model.py"
if [[ ! -f "$TARGET" ]]; then
    echo "$PREFIX ERROR: expected file missing: $TARGET" >&2
    exit 1
fi
python3 "$MOD_DIR/patch_mhc.py" "$TARGET"
