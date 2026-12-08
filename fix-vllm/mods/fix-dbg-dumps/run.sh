#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Fix the two buggy [DBG-*] dumps baked into the base B12X image so they read
# the ACTUAL cache slot (not the sm[:8] index), print strides, and dump raw
# uint8 bytes comparable to the sparkinfer decode diagnostic.
#
# [DBG-comp]   in fused_compress_quant_cache.py  (writer-side record dump)
# [DBG-state2] in compressor.py                  (state-cache dump)
#
# Python-only, idempotent. The dumps stay gated by the existing
# `not torch.cuda.is_current_stream_capturing()` guard.
set -euo pipefail
PREFIX="[fix-dbg-dumps]"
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

python3 "$MOD_DIR/patch_dbg_dumps.py" "$VLLM_DIR"
