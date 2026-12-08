#!/usr/bin/env bash
# Reproducible production-image build from the clean vllm-node-b12x base
# (build-and-copy.sh --exp-b12x output). Runs the real builder detached in a
# new session so it keeps going even if the vllm_node server is OOM-killed,
# and retries the build if the build container is killed mid-way.
#
# Usage:
#   ./build-dsv4-repro.sh                 # build production image (detached)
#   LOG=/path/to/log ./build-dsv4-repro.sh
#   OUT_IMAGE=name ./build-dsv4-repro.sh
#   MAX_TRIES=5 ./build-dsv4-repro.sh
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="${LOG:-/tmp/opencode/build-dsv4-repro.log}"
OUT_IMAGE="${OUT_IMAGE:-vllm-node-dsv4-b12x-sparkinfmoe-test:latest}"
MAX_TRIES="${MAX_TRIES:-3}"

run_build() {
    FORCE=1 BASE_IMAGE=vllm-node-b12x:latest OUT_IMAGE="$OUT_IMAGE" \
        MOD_PROFILE=sparkinfmoe "$SCRIPT_DIR/build-dsv4-image.sh" >> "$LOG" 2>&1
}

if [[ "${DETACH:-1}" == "1" ]]; then
    # New session: survives the shell and the server being OOM-killed.
    # DETACH must be exported as an env var (a positional arg is not inherited).
    setsid nohup env DETACH=0 bash "$0" >> "$LOG" 2>&1 &
    echo "started detached build (pid $!) -> $LOG"
    exit 0
fi

for ((i = 1; i <= MAX_TRIES; i++)); do
    echo "=== attempt $i/$MAX_TRIES $(date -Is) ===" >> "$LOG"
    if run_build; then
        echo "=== BUILD SUCCEEDED: $OUT_IMAGE $(date -Is) ===" >> "$LOG"
        exit 0
    fi
    echo "=== attempt $i failed (likely OOM); waiting 30s then retrying ===" >> "$LOG"
    sleep 30
done

echo "=== BUILD FAILED after $MAX_TRIES attempts $(date -Is) ===" >> "$LOG"
exit 1
