#!/bin/bash
# Experimental: enable nvfp4_ds_mla in the non-B12X 0.34 DSV4 FlashInfer path.
#
# Source: the GaelicThunder recipe's DSV4-One-DGX-Spark overlay
# (../DeepSeek-V4-Flash-Vision-One-DGX-Spark/overlay/dsvision).
set -euo pipefail
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM_DIR="$(python3 -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')"
python3 "$MOD_DIR/patch_nvfp4.py" "$VLLM_DIR"
