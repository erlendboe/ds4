#!/bin/bash
# Remove the baked-in [DBG...] diagnostic prints so the server is quiet.
#
# The base image has many [DBG]/[DBG-*] prints in hot paths (FlashInfer b12x
# MLA, vLLM compressor / fused-compress / model forward). They flood stderr
# (17k+ lines during priming) and make the cluster health check fail. This
# strips them at build time. The [diag-*] prints are env-gated and are left
# untouched (they only print when VLLM_DIAG_* is "1").
#
# To reproduce the fault-finding build instead, use MOD_PROFILE=diag (which
# omits this mod) — see fix-vllm/DEBUGGING.md.
#
# Idempotent.
set -euo pipefail
PREFIX="[fix-silence-dbg]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 "$MOD_DIR/strip_dbg_prints.py"

echo "$PREFIX done"
