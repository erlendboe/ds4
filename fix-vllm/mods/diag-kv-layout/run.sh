#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Dump the KV cache layout (per-layer byte offsets, strides, page sizes) and
# detect overlapping / out-of-bounds views. Gated by VLLM_DIAG_KV_LAYOUT=1.
# Python-only, idempotent. Helps diagnose the true-432 NVFP4 state-cache
# corruption where the MLA compressor state view overlaps the KV payload.
set -euo pipefail

PREFIX="[diag-kv-layout]"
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

TARGET="$VLLM_DIR/v1/worker/utils.py"
if [[ ! -f "$TARGET" ]]; then
    echo "$PREFIX ERROR: expected file missing: $TARGET" >&2
    exit 1
fi

python3 "$MOD_DIR/patch_layout_dump.py" "$TARGET"
