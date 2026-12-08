#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Swap the vllm_exl3 plugin's routed-expert MoE path for the K2-patched
# in-tree EXL3 implementation, which routes the EXL3 mixed-trellis decode
# through sparkinfer's fused_moe (the kernel the old dsvision-spark server
# used). The new plugin's own kernels are ~20% slower on the mixed-K pack.
#
# Requires `port-sparkinfer-mla` earlier in the profile (it installs the
# sparkinfer package that these K2 overlay files patch).
set -euo pipefail

PREFIX="[sparkinfer-moe-swap]"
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
EXL3_PKG="$SITE_PACKAGES/vllm_exl3"
if [[ ! -d "$EXL3_PKG" ]]; then
    echo "$PREFIX ERROR: vllm_exl3 plugin not found at $EXL3_PKG" >&2
    exit 1
fi
if [[ ! -d "$SITE_PACKAGES/sparkinfer" ]]; then
    echo "$PREFIX ERROR: sparkinfer not installed (run port-sparkinfer-mla first)" >&2
    exit 1
fi
echo "$PREFIX vLLM at $VLLM_DIR"

# Keep the original plugin files for reference / rollback (once).
for f in exl3.py __init__.py; do
    if [[ -f "$EXL3_PKG/$f" && ! -f "$EXL3_PKG/$f.newplugin" ]]; then
        cp "$EXL3_PKG/$f" "$EXL3_PKG/$f.newplugin"
    fi
done

# Swap in the K2-patched in-tree EXL3 config/MoE method and the tolerant
# package register().
cp "$MOD_DIR/exl3.py" "$EXL3_PKG/exl3.py"
cp "$MOD_DIR/__init__.py" "$EXL3_PKG/__init__.py"
find "$EXL3_PKG" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
echo "$PREFIX installed K2-patched exl3.py + __init__.py"

# Apply the K2 sparkinfer overlay (mixed-trellis / w4a16 K2 widening).
while IFS= read -r f; do
    mkdir -p "$SITE_PACKAGES/$(dirname "$f")"
    cp "$MOD_DIR/si_overlay/$f" "$SITE_PACKAGES/$f"
done < <(cd "$MOD_DIR/si_overlay" && find sparkinfer -name '*.py' | sort)
find "$SITE_PACKAGES/sparkinfer" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
echo "$PREFIX applied sparkinfer K2 overlay ($(cd "$MOD_DIR/si_overlay" && find sparkinfer -name '*.py' | wc -l) files)"

# Verify the package registers the swapped Exl3Config (fatal).
python3 - <<'PY'
import logging
logging.disable(logging.WARNING)
import vllm_exl3
vllm_exl3.register()
from vllm.model_executor.layers.quantization import get_quantization_config
cfg = get_quantization_config("exl3")
assert cfg.__name__ == "Exl3Config", cfg
print("[sparkinfer-moe-swap] vllm_exl3.register() OK")
PY

# The MoE kernel import may need a CUDA driver; warn rather than fail a
# CPU-only build container.
python3 - <<'PY' || echo "[sparkinfer-moe-swap] WARN: sparkinfer.moe import deferred to runtime"
import sparkinfer.moe.fused_moe as fm
assert hasattr(fm, "prepare_weights") and hasattr(fm, "run")
print("[sparkinfer-moe-swap] sparkinfer.moe.fused_moe import OK")
PY
