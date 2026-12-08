#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Fix DeepSeek V4 SM12x (GB10) o_proj fp8_einsum crash.
#
# Symptom this fixes (seen on eugr b12x with --attention-backend
# FLASHINFER_MLA_SPARSE_DSV4, at profile/dummy-run after tensors load):
#   RuntimeError: Assertion error (.../DeepGEMM/csrc/.../layout.hpp:39): t.dim() == N
#   at vllm/models/deepseek_v4/nvidia/ops/o_proj.py in deep_gemm_fp8_o_proj -> fp8_einsum
#
# Root cause: on SM12x the fp8_einsum o_proj needs the (1, 128, 128) recipe with
# TMA-aligned scales and 3D (n_groups, o_lora_rank, D) weight/scale operands.
# The default code picks (1, 1, 128) for major>=10 and passes the flat
# (n_groups*o_lora_rank, D) checkpoint weight -> DeepGEMM shape assert.
#
# ollie's stack bakes this Python-only repair into his image (upstream vllm
# commit 8284955, "Make SM12x fp8_einsum o_proj survive real checkpoints").
# eugr's b12x fork does NOT carry it (o_proj.py unchanged there since 09-08),
# so this mod applies the same Python-only source fix to the live container.
# No recompile. Idempotent.
set -euo pipefail

PREFIX="[fix-dsv4-sm12x-oproj]"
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

OPROJ="$VLLM_DIR/models/deepseek_v4/nvidia/ops/o_proj.py"
if [[ ! -f "$OPROJ" ]]; then
    echo "$PREFIX ERROR: expected file missing: $OPROJ" >&2
    exit 1
fi

python3 "$MOD_DIR/patch_o_proj.py" "$OPROJ"
