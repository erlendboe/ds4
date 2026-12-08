#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# fix-dsv4-expert-mapping/run.sh
# Fixes KeyError in DeepSeek-V4 expert mapping loop (Issue #42769).
# 1) Adds rank-sliced EXL3 weight-name normalization so `*.rank<N>.<field>`
#    names map onto the routed-expert params (e.g. w13_mcg / w13_trellis).
# 2) Skips mappings whose target param is absent, instead of crashing on
#    `param = params_dict[name_mapped]`.

set -e

PREFIX="[fix-dsv4-expert-mapping]"
MODEL_PY="/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/model.py"

if [ ! -f "$MODEL_PY" ]; then
    echo "$PREFIX ERROR: $MODEL_PY not found"
    exit 1
fi

# Idempotency check
if grep -q "DSV4_EXPERT_MAPPING_FIX" "$MODEL_PY" 2>/dev/null; then
    echo "$PREFIX already patched - skipping"
    exit 0
fi

echo "$PREFIX patching expert mapping loop..."

python3 - "$MODEL_PY" <<'PYEOF'
import sys

path = sys.argv[1]
src = open(path).read()

# --- 1. Add module-level rank-sliced helpers after the mm_preprocess import ---
helpers = '''
# DSV4_EXPERT_MAPPING_FIX
_DSV4_RANK_SLICED_WEIGHT_RE = re.compile(
    r"^(?P<prefix>.+)\\.rank(?P<rank>\\d+)\\.(?P<field>trellis|suh|svh|mcg|mul1)$"
)


def normalize_rank_sliced_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    normalize,
) -> Iterable[tuple[str, torch.Tensor]]:
    """Normalize local TP tensor names and discard non-local rank payloads."""
    for name, weight in weights:
        if normalize is not None:
            name = normalize(name)
            if name is None:
                continue
        yield name, weight
'''
anchor_import = "from ..common.mm_preprocess import IMAGE_SENTINEL_BASE_ID"
assert anchor_import in src, "mm_preprocess import anchor not found"
src = src.replace(anchor_import, anchor_import + helpers, 1)

# --- 2. Add rank_sliced_name lookup before the weights loop ---
anchor_loop = "        for name, loaded_weight in weights:"
assert anchor_loop in src, "weights loop anchor not found"
rank_lookup = (
    "        rank_sliced_name = getattr(\n"
    "            self.quant_config, \"normalize_rank_sliced_weight_name\", None\n"
    "        )\n"
)
src = src.replace(anchor_loop, rank_lookup + anchor_loop, 1)

# --- 3. Wrap the weights iteration with the normalizer ---
src = src.replace(
    "        for name, loaded_weight in weights:",
    "        for name, loaded_weight in normalize_rank_sliced_weights(\n"
    "            weights, rank_sliced_name\n"
    "        ):",
    1,
)

# --- 4. Fix the expert mapping loop: skip absent params ---
old_success = (
    "                        name_mapped = name.replace(weight_name, param_name)\n"
    "                        if is_pp_missing_parameter(name_mapped, self):\n"
    "                            continue\n"
    "                        param = params_dict[name_mapped]\n"
)
new_success = (
    "                        name_mapped = name.replace(weight_name, param_name)\n"
    "                        if is_pp_missing_parameter(name_mapped, self):\n"
    "                            continue\n"
    "                        if name_mapped not in params_dict:\n"
    "                            continue\n"
    "                        param = params_dict[name_mapped]\n"
)
assert old_success in src, "expert mapping block not found"
src = src.replace(old_success, new_success, 1)

open(path, "w").write(src)
print("SUCCESS: Applied rank-sliced normalization + expert mapping fix")
PYEOF

echo "$PREFIX done"
