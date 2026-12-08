#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Dump the exact 432-byte NVFP4 records the sparkinfer decode reads. Gated by
# VLLM_DIAG_NVFP4_DECODE=1. Python-only, idempotent. Distinguishes "writer wrote
# garbage" from "decode math misreads a valid record".
set -euo pipefail

PREFIX="[diag-nvfp4-decode]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VLLM_DIR=""
for cand in \
    "${VLLM_SITE_PACKAGES:-/nonexistent}/vllm" \
    /usr/local/lib/python3.12/dist-packages/vllm \
    /usr/lib/python3/dist-packages/vllm; do
    if [[ -d "$cand" ]]; then VLLM_DIR="$cand"; break; fi
done
if [[ -z "$VLLM_DIR" ]] && command -v python3 >/dev/null 2>&1; then
    VLLM_DIR="$(python3 -c 'import vllm, os; print(os.path.dirname(vllm.__file__))' 2>/dev/null || true)"
fi
if [[ -z "$VLLM_DIR" || ! -d "$VLLM_DIR" ]]; then
    echo "$PREFIX ERROR: vLLM package not found" >&2
    exit 1
fi
echo "$PREFIX vLLM at $VLLM_DIR"

python3 "$MOD_DIR/patch_nvfp4_decode.py" "$VLLM_DIR"
