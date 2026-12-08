#!/bin/bash
# Remove the dead [DBG-comp] cache-read computation left behind by the print
# silencer; it raises IndexError on concurrent requests. Idempotent.
set -euo pipefail
PREFIX="[fix-dbg-dump-compute]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${VLLM_SITE_PACKAGES:-/usr/local/lib/python3.12/dist-packages}/vllm/models/deepseek_v4/common/ops/fused_compress_quant_cache.py"
python3 "$MOD_DIR/patch_remove_dump.py" "$TARGET"
python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$TARGET"
echo "$PREFIX done"
