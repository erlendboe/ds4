#!/bin/bash
# Route the DSV4 NVFP4 (432-byte) dual-cache prefill gather to the NVFP4-aware
# GLM gather in SparkInfer's prefill_mg.py.
#
# Bug: the port-sparkinfer-mla snapshot calls io_issue_gather_dsv4_nope for the
# MAIN and EXTRA gathers inside the has_extra (dual-cache) streaming loop.  That
# helper hardcodes the FP8 (576/448) geometry, so the 432-byte NVFP4 records are
# read at the wrong stride -> nan prefill output (gibberish) on the true-432
# path.  The 584 padded path is unaffected (different gather geometry).
#
# SparkInfer twin of fix-nvfp4-prefill-gather (which patches the FlashInfer b12x
# copy).  Kept as a standalone mod so it is re-applied on every build and
# survives a port-sparkinfer-mla source refresh; a source drift fails loudly.
#
# Python-only, idempotent.  Must run AFTER port-sparkinfer-mla installs the
# package into site-packages.
set -euo pipefail
PREFIX="[fix-sparkinfer-nvfp4-gather]"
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

python3 "$MOD_DIR/patch_sparkinfer_nvfp4_gather.py" "$TARGET"

python3 - "$TARGET" <<'PY'
import sys, py_compile
py_compile.compile(sys.argv[1], doraise=True)
print("[fix-sparkinfer-nvfp4-gather] syntax OK")
PY
