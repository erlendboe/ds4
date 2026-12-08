#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Enable the true-432 nvfp4_ds_mla MLA cache path in the B12X stack (attention,
# sparse SWA, b12x page sizing and compressor). Source: the GaelicThunder
# recipe's DSV4-One-DGX-Spark overlay (../DeepSeek-V4-Flash-Vision-One-DGX-Spark
# /overlay/dsvision). Run with VLLM_DSV4_PADDED_NVFP4=0 to keep the nvfp4 cache
# at 432 bytes/token.
set -euo pipefail
PREFIX="[fix-dsv4-nvfp4-mla]"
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
if [[ -z "$VLLM_DIR" || ! -d "$VLLM_DIR" ]]; then
    echo "$PREFIX ERROR: vLLM package not found" >&2
    exit 1
fi
echo "$PREFIX vLLM at $VLLM_DIR"

python3 "$MOD_DIR/patch_nvfp4_mla.py" "$VLLM_DIR"

python3 - "$VLLM_DIR" <<'PY'
import sys, py_compile
vllm = sys.argv[1]
site = "/".join(vllm.split("/")[:-1])
for rel in (
    "models/deepseek_v4/attention.py",
    "v1/attention/backends/mla/sparse_swa.py",
    "models/deepseek_v4/nvidia/b12x.py",
    "models/deepseek_v4/compressor.py",
):
    py_compile.compile(f"{vllm}/{rel}", doraise=True)
py_compile.compile(f"{site}/flashinfer/experimental/b12x/attention/compressed_sparse_mla/_preparation.py", doraise=True)
py_compile.compile(f"{site}/flashinfer/experimental/b12x/attention/_shared/mla/traits.py", doraise=True)
py_compile.compile(f"{site}/flashinfer/experimental/b12x/attention/_shared/mla/kernel.py", doraise=True)
py_compile.compile(f"{site}/flashinfer/experimental/b12x/attention/_shared/mla/compressed_api.py", doraise=True)
py_compile.compile(f"{site}/flashinfer/experimental/b12x/attention/_shared/mla/prefill.py", doraise=True)
py_compile.compile(f"{site}/vllm/models/deepseek_v4/common/ops/fused_compress_quant_cache.py", doraise=True)
print("[fix-dsv4-nvfp4-mla] syntax OK")
PY
