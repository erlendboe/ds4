#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Route the DSV4 NVFP4 prefill gather through the NVFP4-aware GLM gather.
#
# Bug: the b12x prefill dispatch sends the DSV4 NVFP4 (432-byte record) path to
# io_issue_gather_dsv4_nope because is_glm/is_dsv41 are False for ModelType.DSV4.
# That helper hardcodes _DSV4_IO_STRIDE=576 and _DSV4_NOPE_BYTES=448 (the fp8
# geometry), so 432-byte NVFP4 records are read at the wrong per-token stride
# and wrong copy length -> garbage prefill attention output (o ~1e3-1e38, NaN).
#
# Fix: send the NVFP4 path to io_issue_gather_glm_mg, which selects
# _NVFP4_IO_STRIDE=432 / _NVFP4_NOPE_SCALE_BYTES=288 when scale_format==2 and
# dsv41=False. The two has_extra branches also hardcode dsv41=True; make them
# pass dsv41=is_dsv41 so the NVFP4 arm does not take the DSV4.1 (528/288) arm.
#
# Python-only, idempotent. Patches the flashinfer b12x prefill_mg.py.
#
# Source: the GaelicThunder recipe's DSV4-One-DGX-Spark overlay
# (../DeepSeek-V4-Flash-Vision-One-DGX-Spark/overlay/dsvision).
set -euo pipefail
PREFIX="[fix-nvfp4-prefill-gather]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Locate the b12x prefill_mg.py (flashinfer package, not vllm).
TARGET=""
for cand in \
    "${FLASHINFER_SITE_PACKAGES:-/nonexistent}/flashinfer/experimental/b12x/attention/_shared/mla/prefill_mg.py" \
    /usr/local/lib/python3.12/dist-packages/flashinfer/experimental/b12x/attention/_shared/mla/prefill_mg.py \
    /usr/lib/python3/dist-packages/flashinfer/experimental/b12x/attention/_shared/mla/prefill_mg.py; do
    if [[ -f "$cand" ]]; then TARGET="$cand"; break; fi
done
if [[ -z "$TARGET" ]] && command -v python3 >/dev/null 2>&1; then
    TARGET="$(python3 -c 'import flashinfer, os; print(os.path.join(os.path.dirname(flashinfer.__file__), "experimental/b12x/attention/_shared/mla/prefill_mg.py"))' 2>/dev/null || true)"
fi
if [[ -z "$TARGET" || ! -f "$TARGET" ]]; then
    echo "$PREFIX ERROR: flashinfer b12x prefill_mg.py not found" >&2
    exit 1
fi
echo "$PREFIX target $TARGET"

python3 "$MOD_DIR/patch_nvfp4_prefill_gather.py" "$TARGET"

python3 - "$TARGET" <<'PY'
import sys, py_compile
py_compile.compile(sys.argv[1], doraise=True)
print("[fix-nvfp4-prefill-gather] syntax OK")
PY
