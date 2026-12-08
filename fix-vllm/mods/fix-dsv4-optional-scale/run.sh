#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# fix-dsv4-optional-scale/run.sh
# Fixes KeyError for optional scale tensors in DeepSeek-V4 load_weights.
# Targets eugr vLLM 0.30.1rc1.dev85 (September 2026 snapshot).
#
# MUST run inside the container after it starts, before vLLM launches.
# Patches ALL occurrences of "param = params_dict[name]" in model.py.

set -e

PREFIX="[fix-dsv4-optional-scale]"
MODEL_PY="/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/model.py"

if [ ! -f "$MODEL_PY" ]; then
    echo "$PREFIX ERROR: $MODEL_PY not found"
    exit 1
fi

echo "$PREFIX checking $MODEL_PY..."

# Count total occurrences
total=$(grep -c "param = params_dict\[name\]" "$MODEL_PY" 2>/dev/null || true)
echo "$PREFIX found $total occurrence(s) of 'param = params_dict[name]'"

if [ "$total" -eq 0 ]; then
    echo "$PREFIX already patched or pattern not found - checking..."
    if grep -q "params_dict.get(name)" "$MODEL_PY" 2>/dev/null; then
        echo "$PREFIX already patched - skipping"
        exit 0
    fi
    echo "$PREFIX ERROR: pattern not found and not patched!"
    exit 1
fi

echo "$PREFIX applying fix to all $total occurrence(s)..."

python3 - "$MODEL_PY" <<'PYEOF'
import sys
import re

path = sys.argv[1]
lines = open(path).read().split("\n")

# Pattern for the exact buggy line
crash_pattern = re.compile(r"^(\s*)param\s*=\s*params_dict\[name\]")

patched = 0
new_lines = []
i = 0
while i < len(lines):
    line = lines[i]
    match = crash_pattern.match(line)
    if match:
        indent = match.group(1)
        # Replace with safe lookup
        new_lines.extend([
            f"{indent}param = params_dict.get(name)",
            f"{indent}if param is None:",
            f"{indent}    # Optional tensor not present as parameter; skip it.",
            f"{indent}    continue",
        ])
        patched += 1
        print(f"  Patched line {i+1}: {line.strip()}")
    else:
        new_lines.append(line)
    i += 1

open(path, "w").write("\n".join(new_lines))
print(f"SUCCESS: Patched {patched} occurrence(s)")
PYEOF

# Verify
if grep -q "params_dict.get(name)" "$MODEL_PY"; then
    if grep -q "param = params_dict\[name\]" "$MODEL_PY"; then
        echo "$PREFIX WARNING: some occurrences still unpatched!"
        exit 1
    fi
    echo "$PREFIX VERIFIED: all occurrences patched"
else
    echo "$PREFIX ERROR: fix not found after patching!"
    exit 1
fi
echo "$PREFIX done"
