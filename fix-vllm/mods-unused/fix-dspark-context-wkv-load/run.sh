#!/bin/bash
# Patch DSpark draft-model load_weights to load the fused context_wkv_proj
# weight (single tensor, no per-shard shard_id).
set -euo pipefail

PREFIX="[fix-dspark-context-wkv-load]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-$DEFAULT_PYTHON_ROOT}}"
PATCHER="$MOD_DIR/patch_dspark.py"

if ! python3 -c "import vllm" 2>/dev/null; then
    echo "$PREFIX vLLM not installed - nothing to patch" >&2
    exit 1
fi

echo "=== DSpark context-wkv load mod ==="

python3 "$PATCHER" "$PYTHON_ROOT"

echo "$PREFIX OK: fused context_wkv_proj weight loads correctly."
echo "=== OK ==="
