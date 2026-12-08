#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Route the true-432 nvfp4_ds_mla SWA KV write through an nvfp4 record writer.
#
# The stock fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert op writes the
# fp8_ds_mla UE8M0 layout (448 fp8 + 8 scale + 128 bf16). For nvfp4_ds_mla the
# reader expects (256 E2M1 + 32 E4M3 group-16 scales + 16 pad + 128 bf16), so
# the SWA records are garbage and the decode blows up. This installs a Triton
# nvfp4-432 SWA writer (mirror of the compressor's nvfp4 branch) and branches
# to it for nvfp4_ds_mla when VLLM_DSV4_PADDED_NVFP4 is off.
#
# Source: the GaelicThunder recipe's DSV4-One-DGX-Spark overlay
# (../DeepSeek-V4-Flash-Vision-One-DGX-Spark/overlay/dsvision).
set -euo pipefail
PREFIX="[fix-nvfp4-swa-write]"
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

OPS="$VLLM_DIR/models/deepseek_v4/common/ops"
cp "$MOD_DIR/nvfp4_swa_insert.py" "$OPS/nvfp4_swa_insert.py"
echo "$PREFIX installed nvfp4_swa_insert.py"

python3 "$MOD_DIR/patch_nvfp4_swa.py" "$VLLM_DIR"

# The DSpark draft model's context-KV insert bypasses the attention wrapper and
# calls the raw fp8 op directly; route it through the nvfp4 writer too.
python3 "$MOD_DIR/patch_dspark_nvfp4.py" "$VLLM_DIR"

python3 - "$VLLM_DIR" <<'PY'
import sys, py_compile
vllm = sys.argv[1]
py_compile.compile(f"{vllm}/models/deepseek_v4/attention.py", doraise=True)
py_compile.compile(
    f"{vllm}/models/deepseek_v4/common/ops/nvfp4_swa_insert.py", doraise=True
)
py_compile.compile(f"{vllm}/models/deepseek_v4/nvidia/dspark.py", doraise=True)
print("[fix-nvfp4-swa-write] syntax OK")
PY
