#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Fix FlashInfer DSV4 SM120 "attention workspace insufficient" during CUDA-graph
# capture. Python-only, no recompile. Idempotent.
#
# Symptom (DGX Spark / GB10 / SM121, FLASHINFER_MLA_SPARSE_DSV4 + DSpark):
#   ValueError: attention workspace insufficient for resolved plan
#   at flashinfer/mla/_sparse_mla_sm120/_prepared.py:655 in functional_run,
#   during profile_cudagraph_memory (CUDA graph FULL capture) at startup.
#
# Root cause: vLLM allocates a fixed 128 MiB workspace for the DSV4 SM120
# sparse-MLA decode path; the 2026-09-18 FlashInfer refactor (#5197) raised the
# resolved-plan requirement above that at the shapes this recipe captures.
# Patch raises the buffer to 512 MiB (Python-only, no rebuild).
set -euo pipefail

PREFIX="[fix-dsv4-sm12x-workspace]"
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

TARGET="$VLLM_DIR/models/deepseek_v4/nvidia/flashinfer_sparse.py"
if [[ ! -f "$TARGET" ]]; then
    echo "$PREFIX ERROR: expected file missing: $TARGET" >&2
    exit 1
fi

python3 "$MOD_DIR/patch_workspace.py" "$TARGET"
