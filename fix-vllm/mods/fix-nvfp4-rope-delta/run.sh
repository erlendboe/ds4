#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Restore the dropped dual-cache rope_delta in the b12x NVFP4 prefill QK-RoPE.
#
# Bug: the b12x prefill kernel resolves the MAIN vs EXTRA (indexed / c128a)
# cache section by a scalar rope_delta between the two base pointers.  The DSV4
# QK-RoPE helper (s2_qk_rope_global_mg_dsv4) applies it; the NVFP4 helper
# (s2_qk_rope_regs_mg_glm) does not.  So on the true 432-byte NVFP4 path every
# dual-cache EXTRA tile reads its rope from the MAIN cache base pointer while
# using the EXTRA cache's page size / block stride -> corrupted QK-RoPE ->
# long-prompt gibberish.  The padded 584 path takes the DSV4 helper and is
# unaffected.
#
# Python-only, idempotent.  Patches the flashinfer b12x prefill_mg.py.
#
# Source: the GaelicThunder recipe's DSV4-One-DGX-Spark overlay
# (../DeepSeek-V4-Flash-Vision-One-DGX-Spark/overlay/dsvision).
set -euo pipefail
PREFIX="[fix-nvfp4-rope-delta]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TARGET=""
for cand in \
  "${FLASHINFER_SITE_PACKAGES:-/nonexistent}/flashinfer/experimental/b12x/attention/_shared/mla/prefill_mg.py" \
  /usr/local/lib/python3.12/dist-packages/flashinfer/experimental/b12x/attention/_shared/mla/prefill_mg.py \
  /usr/lib/python3/dist-packages/flashinfer/experimental/b12x/attention/_shared/mla/prefill_mg.py; do
  if [[ -f "$cand" ]]; then TARGET="$cand"; break; fi
done
if [[ -z "$TARGET" ]]; then
  echo "$PREFIX ERROR: b12x prefill_mg.py not found" >&2
  exit 1
fi
echo "$PREFIX target $TARGET"

python3 "$MOD_DIR/patch_nvfp4_rope_delta.py" "$TARGET"

python3 - "$TARGET" <<'PY'
import sys, py_compile
py_compile.compile(sys.argv[1], doraise=True)
print("[fix-nvfp4-rope-delta] syntax OK")
PY
