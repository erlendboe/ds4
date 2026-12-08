#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# fix-dsv4-vl-image-dtype/run.sh
# The DeepSeek-V4 vision tower creates the four image sentinel params
# (image_start / image_end / image_newline / image_pad) hardcoded as
# float32, but the checkpoint stores them as bfloat16. vLLM's loader then
# emits "Attempted to load weight image_* with dtype torch.bfloat16 into
# parameter with dtype torch.float32" for every layer. Create them in the
# model dtype instead so the weights load without a cast warning.

set -e

PREFIX="[fix-dsv4-vl-image-dtype]"
VL_MODEL_PY="/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/common/vl_model.py"

if [ ! -f "$VL_MODEL_PY" ]; then
    echo "$PREFIX ERROR: $VL_MODEL_PY not found"
    exit 1
fi

# Idempotency check
if grep -q "DSV4_VL_IMAGE_DTYPE_FIX" "$VL_MODEL_PY" 2>/dev/null; then
    echo "$PREFIX already patched - skipping"
    exit 0
fi

echo "$PREFIX patching vision image sentinel dtype..."

python3 - "$VL_MODEL_PY" <<'PYEOF'
import sys

path = sys.argv[1]
src = open(path).read()

old = (
    "                        nn.Parameter(\n"
    "                            torch.empty(config.hidden_size, dtype=torch.float32)\n"
    "                        ),\n"
)
new = (
    "                        nn.Parameter(\n"
    "                            torch.empty(\n"
    "                                config.hidden_size, dtype=model_config.dtype\n"
    "                            )\n"
    "                        ),  # DSV4_VL_IMAGE_DTYPE_FIX\n"
)
assert old in src, "image sentinel float32 anchor not found"
src = src.replace(old, new, 1)

open(path, "w").write(src)
print("SUCCESS: Applied vision image sentinel dtype fix")
PYEOF

echo "$PREFIX done"
