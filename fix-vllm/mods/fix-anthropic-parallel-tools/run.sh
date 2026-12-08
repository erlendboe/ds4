#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# Fix parallel tool calls on the Anthropic /v1/messages streaming adapter (the
# V4.1 parser streams all names before all arguments, which the stock adapter
# mishandles, emitting empty inputs for every call but the last). The OpenAI
# /v1/chat/completions adapter is index-keyed and unaffected. Idempotent.
set -euo pipefail
PREFIX="[fix-anthropic-parallel-tools]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${VLLM_SITE_PACKAGES:-/usr/local/lib/python3.12/dist-packages}/vllm/entrypoints/anthropic/serving.py"
python3 "$MOD_DIR/patch_serving.py" "$TARGET"
python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$TARGET"
echo "$PREFIX done"
