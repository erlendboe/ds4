#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Install vllm-exl3 plugin with a compatible ExLlamaV3 version, patched for aarch64.
set -euo pipefail

PREFIX="[vllm-exl3-plugin]"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if python3 -c "import vllm_exl3" 2>/dev/null; then
    echo "$PREFIX vllm_exl3 already installed - skipping build"
else
    echo "$PREFIX checking build prerequisites"
    for cmd in git pip python3 nvcc; do
        if ! command -v "$cmd" >/dev/null 2>&1; then
            echo "$PREFIX ERROR: missing prerequisite: $cmd" >&2
            exit 1
        fi
    done

    # --- Configuration ---
    EXLLAMAV3_REPO="https://github.com/turboderp-org/exllamav3.git"
    EXLLAMAV3_REF="${EXLLAMAV3_REF:-v1.4.5}"
    VLLM_EXL3_REPO="https://github.com/vcruz305/vllm-exl3"
    VLLM_EXL3_REF="${VLLM_EXL3_REF:-main}"

    # --- Download the aarch64 patch script from the DeepSeek recipe ---
    PATCH_SCRIPT="/tmp/patch_exllamav3_aarch64.py"
    echo "$PREFIX downloading aarch64 patch script"
    curl -L -o "$PATCH_SCRIPT" \
      "https://raw.githubusercontent.com/vcruz305/DeepSeek-V4-Flash-Vision-EXL3-MixedK-DGX-Spark-recipe/main/scripts/patch_exllamav3_aarch64.py" || {
        echo "$PREFIX ERROR: Failed to download aarch64 patch script" >&2
        exit 1
    }

    # --- Build ExLlamaV3 (patched) ---
    EXLLAMAV3_DIR="/tmp/exllamav3_build"
    rm -rf "$EXLLAMAV3_DIR"
    git clone --depth 1 --branch "$EXLLAMAV3_REF" "$EXLLAMAV3_REPO" "$EXLLAMAV3_DIR" || {
        echo "$PREFIX ERROR: Failed to clone ExLlamaV3 at ref $EXLLAMAV3_REF" >&2
        exit 1
    }
    cd "$EXLLAMAV3_DIR"

    echo "$PREFIX applying aarch64 patch to ExLlamaV3"
    python3 "$PATCH_SCRIPT" "$EXLLAMAV3_DIR/exllamav3/exllamav3_ext" || {
        echo "$PREFIX ERROR: Failed to apply aarch64 patch" >&2
        exit 1
    }

    echo "$PREFIX building ExLlamaV3 extension ($EXLLAMAV3_REF)"
    export TORCH_CUDA_ARCH_LIST="12.1a"
    python3 -m pip install --no-build-isolation . || {
        echo "$PREFIX ERROR: Failed to build ExLlamaV3" >&2
        exit 1
    }

    if ! python3 -c "import torch, exllamav3_ext" 2>/dev/null; then
        echo "$PREFIX ERROR: exllamav3_ext not importable after build" >&2
        exit 1
    fi
    EXLLAMAV3_EXT_DIR=$(python3 -c "
import exllamav3, os
print(os.path.join(os.path.dirname(exllamav3.__file__), 'exllamav3_ext'))
")
    echo "$PREFIX ExLlamaV3 headers: $EXLLAMAV3_EXT_DIR"

    # --- Build the vllm-exl3 plugin ---
    echo "$PREFIX installing vllm-exl3 from $VLLM_EXL3_REF"
    export EXL3_EXT_INCLUDE="$EXLLAMAV3_EXT_DIR"
    unset VLLM_EXL3_NO_CUDA

    python3 -m pip install --no-build-isolation --no-deps \
        "git+${VLLM_EXL3_REPO}@${VLLM_EXL3_REF}" || {
        echo "$PREFIX ERROR: failed to install vllm-exl3" >&2
        exit 1
    }

    if python3 -c "import vllm_exl3; print('vllm_exl3 OK')" 2>/dev/null; then
        echo "$PREFIX vllm-exl3 installed successfully"
    else
        echo "$PREFIX ERROR: verification failed" >&2
        exit 1
    fi
fi

# --- Patch vllm_exl3 for rank-sliced weight-name normalization -------------
# The `main` branch lacks Exl3Config.normalize_rank_sliced_weight_name, so
# DeepSeek-V4 EXL3 checkpoints that store per-TP-rank payloads as
# `*.rank<N>.<field>` never map onto the routed-expert params (w2_mcg etc.),
# leaving codebook markers zero and tripping the "no codebook marker" guard.
echo "$PREFIX patching vllm_exl3 for rank-sliced normalization"
PATCH_SCRIPT="$SCRIPT_DIR/patch_vllm_exl3_ranksliced.py"
python3 "$PATCH_SCRIPT" || {
    echo "$PREFIX ERROR: rank-sliced patch failed" >&2
    exit 1
}

# Verify the method is now present.
if python3 -c "
import vllm_exl3
from vllm_exl3.exl3 import Exl3Config
assert hasattr(Exl3Config, 'normalize_rank_sliced_weight_name'), 'missing method'
print('vllm_exl3 rank-sliced normalization OK')
" 2>/dev/null; then
    echo "$PREFIX rank-sliced normalization verified"
else
    echo "$PREFIX ERROR: rank-sliced normalization verification failed" >&2
    exit 1
fi
