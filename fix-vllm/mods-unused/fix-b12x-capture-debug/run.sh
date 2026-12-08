#!/bin/bash
# Keep B12X debug instrumentation out of CUDA graph capture.
#
# The B12X step6c image contains unconditional [DBG-*] blocks in b12x.py.
# Two of them call .item()/print() during FULL cudagraph capture, which fails:
#   torch.AcceleratorError: CUDA error: operation not permitted when stream is capturing
# and aborts EngineCore startup.
#
# This mod gates every B12X debug block behind VLLM_B12X_DEBUG=1 (default 0)
# and adds a capture guard to the two unguarded blocks. Python-only, no
# recompile. Idempotent.
set -euo pipefail

PREFIX="[fix-b12x-capture-debug]"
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

TARGET="$VLLM_DIR/models/deepseek_v4/nvidia/b12x.py"
if [[ ! -f "$TARGET" ]]; then
    echo "$PREFIX ERROR: expected file missing: $TARGET" >&2
    exit 1
fi

python3 "$MOD_DIR/patch_b12x_debug.py" "$TARGET"
