#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# adapt-dummy-blocks-per-group/run.sh
#
# Port of the spark-ds41f 4.1 "dummy blocks per group" patches (0039 + 0041)
# to the B12X image.
#
# Symptom this addresses: the DeepSeek V4 attention profile fabricates a dummy
# context and hands every KV cache group the same block ids (starting at block
# 0). The groups draw from one pool and overlay the same memory, so the target
# and drafter sliding-window caches read each other's writes in their own
# record format. The first attention layer then returns non-finite rows (NaN),
# which the TileKernels fused gate refuses, and the same co-location corrupts
# the true-432 NVFP4 compressed cache.
#
# Fix: give each KV cache group its own disjoint slice of the block pool after
# the null block, and each request its own blocks within that slice. The
# attention profile allocates one block per group.
#
# Python-only, no recompile. Idempotent. Excludes the upstream tests/ hunks
# because the image does not ship vLLM's test tree.
set -euo pipefail

PREFIX="[adapt-dummy-blocks-per-group]"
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

INPUT_BATCH="$VLLM_DIR/v1/worker/gpu/input_batch.py"
MODEL_RUNNER="$VLLM_DIR/v1/worker/gpu/model_runner.py"
for f in "$INPUT_BATCH" "$MODEL_RUNNER"; do
    if [[ ! -f "$f" ]]; then
        echo "$PREFIX ERROR: expected file missing: $f" >&2
        exit 1
    fi
done

if grep -q "def assign_dummy_blocks" "$INPUT_BATCH" 2>/dev/null; then
    echo "$PREFIX already patched - skipping"
    exit 0
fi

if ! command -v git >/dev/null 2>&1; then
    echo "$PREFIX ERROR: git is required to apply the patches" >&2
    exit 1
fi

SITE_ROOT="$(dirname "$VLLM_DIR")"
cd "$SITE_ROOT"

apply_patch() {
    local patch_file="$1"
    local label="$2"
    if git apply --reverse --check --exclude='tests/*' "$patch_file" 2>/dev/null; then
        echo "$PREFIX $label already applied - skipping"
        return 0
    fi
    if git apply --check --exclude='tests/*' "$patch_file" 2>/dev/null; then
        git apply --exclude='tests/*' "$patch_file"
        echo "$PREFIX $label applied"
        return 0
    fi
    echo "$PREFIX ERROR: $label does not apply to this vLLM" >&2
    return 1
}

apply_patch "$MOD_DIR/0039-dummy-context-disjoint-blocks.patch" "0039 dummy-context-disjoint-blocks"
apply_patch "$MOD_DIR/0041-dummy-blocks-per-group.patch" "0041 dummy-blocks-per-group"

if ! grep -q "def assign_dummy_blocks" "$INPUT_BATCH" 2>/dev/null; then
    echo "$PREFIX ERROR: patch verification failed" >&2
    exit 1
fi
if ! grep -q "assign_dummy_blocks(" "$MODEL_RUNNER" 2>/dev/null; then
    echo "$PREFIX ERROR: model_runner call-site not patched" >&2
    exit 1
fi

python3 -c "import ast,sys; [ast.parse(open(p).read()) for p in sys.argv[1:]]" \
    "$INPUT_BATCH" "$MODEL_RUNNER"
echo "$PREFIX OK: dummy blocks are disjoint per KV cache group"
