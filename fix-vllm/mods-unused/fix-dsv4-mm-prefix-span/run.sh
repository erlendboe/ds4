#!/bin/bash
# Fix DSV4 mm-prefix span derivation in the V2 Model Runner.
#
# ROOT CAUSE (same as ollie-gb10-serving-stacks/fixes/fix-dsv4-mm-prefix-span):
#   V2 model runner's DefaultModelState.prepare_attn derives mm_prefix
#   bidirectional ranges via compute_mm_prefix_ranges -> extract_embeds_range(),
#   which returns only the IMAGE-embed runs (per-row-pair runs of the N-layout),
#   NOT the full sentinel block [pad + IMAGE_START ... IMAGE_END]. The
#   DSL-specific span derivation (mm_prefix_span_leading_pad_modulus=4,
#   mm_prefix_clamp_sliding_window=True) existed only in the V1 runner.
#
#   This mod ports that logic into the V2 runner path (attn_utils.py +
#   model_states/default.py). It is REQUIRED on vLLM trees older than the
#   local-inference-lab fork's 2026-09-08 commit (f9dc27dde5, "Add DeepSeek V4
#   vision support and B12x runtime fixes"). That commit and everything after it
#   already contain this fix natively, so the mod detects that case and skips.
#
# Idempotent + safe on any tree: marker-grep for an already-present equivalent,
# then forward patch, then reverse-detect, else hard error (so a broken launch
# fails fast instead of silently serving wrong attention ranges).

set -euo pipefail

PREFIX="[fix-dsv4-mm-prefix-span]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Locate the installed vLLM package (works for both the b12x fork image and
# upstream-built images). Respect VLLM_SITE_PACKAGES or python resolution.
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

ATTN_UTILS="$VLLM_DIR/v1/worker/gpu/attn_utils.py"
DEFAULT_PY="$VLLM_DIR/v1/worker/gpu/model_states/default.py"
for f in "$ATTN_UTILS" "$DEFAULT_PY"; do
    if [[ ! -f "$f" ]]; then
        echo "$PREFIX ERROR: expected file missing: $f" >&2
        exit 1
    fi
done

# If the span logic is already present in ANY equivalent form (native fork fix
# or previously applied), skip. Presence of the token in attn_utils.py is the
# reliable marker: the native fix and this patch both add it there.
if grep -q "span_leading_pad_modulus" "$ATTN_UTILS" 2>/dev/null; then
    echo "$PREFIX already present in vLLM (native or previously applied) - skipping"
    exit 0
fi

PATCH_FILE="$MOD_DIR/dsv4-mm-prefix-span.patch"
# paths inside the patch are relative to vllm/; patch from parent of vllm/
cd "$(dirname "$VLLM_DIR")"

if patch -p1 --dry-run -N -s < "$PATCH_FILE" 2>/dev/null; then
    echo "$PREFIX applying patch to $VLLM_DIR"
    patch -p1 -N -s < "$PATCH_FILE"
elif patch -p1 --dry-run -R -s < "$PATCH_FILE" 2>/dev/null; then
    echo "$PREFIX already applied - skipping"
else
    echo "$PREFIX ERROR: cannot apply and not already present. This mod targets"
    echo "$PREFIX        pre-2026-09-08 vLLM trees; newer b12x images already"
    echo "$PREFIX        include the fix natively (commit f9dc27dde5)." >&2
    exit 1
fi

# belt-and-braces: verify the fix actually landed
if grep -q "span_leading_pad_modulus" "$ATTN_UTILS" 2>/dev/null; then
    echo "$PREFIX done"
else
    echo "$PREFIX ERROR: patch applied but marker not found - aborting" >&2
    exit 1
fi
