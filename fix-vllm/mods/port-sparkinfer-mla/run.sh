#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Install the pure-Python sparkinfer compressed-MLA kernel and route the B12X
# compressed sparse MLA call to it.
#
# The older dsvision-spark server used sparkinfer's compressed_mla kernel, which
# is faster than FlashInfer's b12x kernel and supports the true 432-byte
# nvfp4_ds_mla cache without the padded 584-byte fallback.
#
# This mod is Python-only and idempotent. After applying it, run with
# VLLM_DSV4_PADDED_NVFP4=0 so the nvfp4 cache stays at 432 bytes/token.
set -euo pipefail

PREFIX="[port-sparkinfer-mla]"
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
if [[ -z "$VLLM_DIR" ]]; then
    echo "$PREFIX ERROR: vLLM package not found" >&2
    exit 1
fi
SITE_PACKAGES="$(dirname "$VLLM_DIR")"
echo "$PREFIX vLLM at $VLLM_DIR"

if [[ ! -d "$MOD_DIR/sparkinfer" ]]; then
    echo "$PREFIX ERROR: sparkinfer package missing next to run.sh" >&2
    exit 1
fi

# Drop stale bytecode from the source image, then install the package.
rm -rf "$SITE_PACKAGES/sparkinfer"
cp -a "$MOD_DIR/sparkinfer" "$SITE_PACKAGES/sparkinfer"
find "$SITE_PACKAGES/sparkinfer" -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
find "$SITE_PACKAGES/sparkinfer" -type f -name '*.pyc' -delete 2>/dev/null || true
echo "$PREFIX installed sparkinfer -> $SITE_PACKAGES/sparkinfer"

TARGET="$VLLM_DIR/models/deepseek_v4/nvidia/b12x.py"
if [[ ! -f "$TARGET" ]]; then
    echo "$PREFIX ERROR: expected file missing: $TARGET" >&2
    exit 1
fi

python3 "$MOD_DIR/patch_b12x_flashinfer.py" "$TARGET"

python3 - <<'PY'
import importlib
import sparkinfer
from sparkinfer.attention import compressed_mla
for name in ("Caps", "plan", "run", "split_chunks_for_contract"):
    assert hasattr(compressed_mla, name), name
print("[port-sparkinfer-mla] import check OK")
PY
