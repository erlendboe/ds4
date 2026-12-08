#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# fix-exl3-fp8-delegate/run.sh
# Route DeepSeek-V4 attention/dense linears to the base fp8 quant method.
#
# Symptom this fixes: with the vllm-exl3 plugin on the new eugr vLLM (0.34),
# the served text is garbage (repeated tokens) even though the model loads.
# Layer 0 attention turns a finite input (absmax ~0.1) into a ~5.9e7 output:
# the WO output projection is applied to UNSCALED fp8 weights.
#
# Root cause: this model's attention/dense weights are block-FP8 with UE8M0
# scales (scale ~2^-12) declared under quantization_config.base_quantization_config.
# The plugin's Exl3Config._non_routed_delegate() only reads
# quantization_config.non_routed_quantization, which this pack omits, so those
# layers fall through to UnquantizedLinearMethod: the raw fp8 weight bytes are
# loaded into a bf16 param and the per-block scale is dropped -> ~4096x
# amplification -> garbage output.
#
# Fix: in Exl3Config.from_config, fall back to base_quantization_config when
# non_routed_quantization is absent, so the plugin delegates non-routed layers
# to the fp8 quant method (scales applied). Python-only source edit; idempotent.
set -euo pipefail

PREFIX="[fix-exl3-fp8-delegate]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-$DEFAULT_PYTHON_ROOT}"
EXL3="$PYTHON_ROOT/vllm_exl3/exl3.py"

if [ ! -f "$EXL3" ]; then
    echo "$PREFIX ERROR: $EXL3 not found" >&2
    exit 1
fi

if grep -q "EXL3_FP8_DELEGATE_FIX" "$EXL3" 2>/dev/null; then
    echo "$PREFIX already patched - skipping"
    exit 0
fi

echo "$PREFIX patching $EXL3 ..."
python3 "$MOD_DIR/patch_exl3.py" "$EXL3"
echo "$PREFIX done"
