#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Fix the DSV4 NVFP4 (432-byte) cache block-stride derivation in the b12x MLA
# paths.  The _cache_block_stride_bytes helpers only honour record_bytes for
# GLM-family / DSV41, so DSV4 NVFP4 falls back to 584 B/token and long sequences
# index the wrong cache page -> garbage prefill attention.  See the patch script
# docstring for the four sites and the ds41 note.
#
# Python-only, idempotent.  Patches the flashinfer b12x mla package.
#
# Source: the GaelicThunder recipe's DSV4-One-DGX-Spark overlay
# (../DeepSeek-V4-Flash-Vision-One-DGX-Spark/overlay/dsvision).
set -euo pipefail
PREFIX="[fix-nvfp4-block-stride]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Locate the b12x _shared/mla directory (flashinfer package, not vllm).
TARGET=""
for cand in \
    "${FLASHINFER_SITE_PACKAGES:-/nonexistent}/flashinfer/experimental/b12x/attention/_shared/mla" \
    /usr/local/lib/python3.12/dist-packages/flashinfer/experimental/b12x/attention/_shared/mla \
    /usr/lib/python3/dist-packages/flashinfer/experimental/b12x/attention/_shared/mla; do
    if [[ -d "$cand" ]]; then TARGET="$cand"; break; fi
done
if [[ -z "$TARGET" ]] && command -v python3 >/dev/null 2>&1; then
    TARGET="$(python3 -c 'import flashinfer, os; print(os.path.join(os.path.dirname(flashinfer.__file__), "experimental/b12x/attention/_shared/mla"))' 2>/dev/null || true)"
fi
if [[ -z "$TARGET" || ! -d "$TARGET" ]]; then
    echo "$PREFIX ERROR: flashinfer b12x _shared/mla not found" >&2
    exit 1
fi
echo "$PREFIX target $TARGET"

python3 "$MOD_DIR/patch_nvfp4_block_stride.py" "$TARGET"

python3 - "$TARGET" <<'PY'
import sys, py_compile, pathlib
for name in ("prefill.py", "prefill_mg.py", "kernel.py"):
    p = pathlib.Path(sys.argv[1]) / name
    py_compile.compile(str(p), doraise=True)
print("[fix-nvfp4-block-stride] syntax OK")
PY
