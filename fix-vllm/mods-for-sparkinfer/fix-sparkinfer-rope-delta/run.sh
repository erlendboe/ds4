#!/bin/bash
# Restore the dropped dual-cache rope_delta in the SparkInfer NVFP4 prefill.
#
# The port-sparkinfer-mla mod installs a pure-Python SM120 sparse-MLA snapshot
# that predates the base_delta refactor.  Without this fix the true 432-byte
# NVFP4 dual-cache prefill reads the QK-RoPE for EXTRA (indexed / c128a) tiles
# from the MAIN cache base pointer while using the EXTRA cache's page size and
# block stride -> corrupted QK-RoPE -> gibberish on any prompt that reaches the
# dual-cache EXTRA section.  Decode is unaffected (different kernel).
#
# This is the SparkInfer twin of fix-nvfp4-rope-delta (which patches the
# FlashInfer b12x copy).  Kept as a standalone mod so it is re-applied on every
# build and survives a port-sparkinfer-mla source refresh; a source drift fails
# loudly instead of silently dropping the fix.
#
# Python-only, idempotent.  Must run AFTER port-sparkinfer-mla installs the
# package into site-packages.
set -euo pipefail
PREFIX="[fix-sparkinfer-rope-delta]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TARGET=""
for cand in \
    "${SPARKINFER_SITE_PACKAGES:-/nonexistent}/sparkinfer/attention/_shared/mla/prefill_mg.py" \
    /usr/local/lib/python3.12/dist-packages/sparkinfer/attention/_shared/mla/prefill_mg.py \
    /usr/lib/python3/dist-packages/sparkinfer/attention/_shared/mla/prefill_mg.py; do
    if [[ -f "$cand" ]]; then TARGET="$cand"; break; fi
done
if [[ -z "$TARGET" ]] && command -v python3 >/dev/null 2>&1; then
    TARGET="$(python3 -c 'import sparkinfer, os; print(os.path.join(os.path.dirname(sparkinfer.__file__), "attention/_shared/mla/prefill_mg.py"))' 2>/dev/null || true)"
fi
if [[ -z "$TARGET" || ! -f "$TARGET" ]]; then
    echo "$PREFIX ERROR: sparkinfer prefill_mg.py not found" >&2
    exit 1
fi
echo "$PREFIX target $TARGET"

python3 "$MOD_DIR/patch_sparkinfer_rope_delta.py" "$TARGET"

python3 - "$TARGET" <<'PY'
import sys, py_compile
py_compile.compile(sys.argv[1], doraise=True)
print("[fix-sparkinfer-rope-delta] syntax OK")
PY
