#!/bin/bash
# start-dsv4.sh - Launch DSV4 Flash Vision (headless DGX Spark)
#
# Sizes the KV cache from the memory actually available on this host (unless
# overridden), leaving a safety reserve free. Adapts automatically to firmware
# changes in total RAM (e.g. 120.x GiB -> 123.18 GiB).
#
# Usage:
#   ./start-dsv4.sh [options]
#
# Options:
#   --rebuild                     rebuild the image even if it already exists
#   --force-rebuild               alias for --rebuild
#   --clean-base                  alias for --rebuild
#   --kv-cache-memory-bytes N     override the auto-sized KV cache (bytes)
#   --max-num-seqs N              override concurrent sequences (default: 2)
#   -h, --help                    show this help
#
# Environment overrides:
#   KV_CACHE_MEMORY_BYTES   fixed KV cache size in bytes (disables auto-sizing)
#   MAX_NUM_SEQS            default 2
#   KV_RESERVE_BYTES        free memory to leave untouched (default: 1 GiB)
#   KV_OVERHEAD_BYTES       activations / cudagraph headroom (default: 2 GiB)
#   MODEL_BYTES             model memory footprint (default: measured from disk)
#   SPEC_METHOD             dspark (default) | suffix_gpu | none
#   DRAFTER                 draft model selector: K128-PERSTAGE (default) | K96-PERSTAGE | K64-PERSTAGE | K128-CODE-V3 | K96 | K96-CODE-V3
#   BASE_IMAGE, IMAGE_NAME, REBUILD, CLEAN_BASE, CTX, INTERNET
set -euo pipefail
DS4_DIR="${DS4_DIR:-$(d=$(dirname "$0"); while [ ! -d "$d/fix-vllm" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done; echo "$d")}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# --- Argument parsing --------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --rebuild|--force-rebuild)    REBUILD=1; shift ;;
        --clean-base)                 CLEAN_BASE=1; shift ;;
        --kv-cache-memory-bytes)      KV_CACHE_MEMORY_BYTES="${2:?missing value}"; shift 2 ;;
        --kv-cache-memory-bytes=*)    KV_CACHE_MEMORY_BYTES="${1#*=}"; shift ;;
        --max-num-seqs)               MAX_NUM_SEQS="${2:?missing value}"; shift 2 ;;
        --max-num-seqs=*)             MAX_NUM_SEQS="${1#*=}"; shift ;;
        -h|--help)                    sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; exit 1 ;;
    esac
done

# --- Configuration -----------------------------------------------------------
SPEC_METHOD="${SPEC_METHOD:-dspark}"
INTERNET="${INTERNET:-0}"
IMAGE_NAME="${IMAGE_NAME:-vllm-node-dsv4-exl3:latest}"
BASE_IMAGE="${BASE_IMAGE:-vllm-node:latest}"
REBUILD="${REBUILD:-0}"
CLEAN_BASE="${CLEAN_BASE:-0}"
BUILD_SCRIPT="${SCRIPT_DIR}/build-dsv4-image.sh"
RUN_RECIPE="${RUN_RECIPE:-${HOME}/Applications/spark-vllm-docker/run-recipe.sh}"

MODEL_DIR="${MODEL_DIR:-${HOME}/models/deepseek-v4-flash-vision-kalibrated-spark}"
DRAFTER="${DRAFTER:-K128-PERSTAGE}"
DSPARK_TOKENS="${DSPARK_TOKENS:-4}"
ADAPTIVE_VERIFICATION="${ADAPTIVE_VERIFICATION:-0}"
DSPARK_DRAFT_PATH_CONTAINER="/models/dsv4-vision/dspark-draft-${DRAFTER,,}"
CTX="${CTX:-350000}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"

RECIPE_NAME="dsv4.yaml"

# NOTE: stopping any running server is done manually. The memory below is
# sampled as-is; stop the current server first if you want the KV cache sized
# from all available RAM.

# --- KV cache auto-sizing ----------------------------------------------------
# Leave this much memory free and this much headroom for activations/graphs.
KV_RESERVE_BYTES="${KV_RESERVE_BYTES:-$((1 * 1024 * 1024 * 1024))}"    # 1 GiB free
KV_OVERHEAD_BYTES="${KV_OVERHEAD_BYTES:-$((2 * 1024 * 1024 * 1024))}"  # 2 GiB headroom

gib() { awk -v b="$1" 'BEGIN { printf "%.2f", b / 1073741824 }'; }

# Total and available RAM from /proc/meminfo (bytes).
TOTAL_MEM_BYTES=$(awk '/^MemTotal:/{print $2 * 1024}' /proc/meminfo)
# MemAvailable climbs while a just-stopped server's memory is being reclaimed.
# Sample a few times and keep the highest value so a stale reading cannot
# under-size the KV cache and make the engine fail to start.
AVAIL_MEM_BYTES=0
for _ in 1 2 3 4 5; do
    _cur=$(awk '/^MemAvailable:/{print $2 * 1024}' /proc/meminfo)
    if [[ "$_cur" -gt "$AVAIL_MEM_BYTES" ]]; then AVAIL_MEM_BYTES=$_cur; fi
    sleep 2
done

# Draft model footprint for the selected drafter (K64 / K96 / K160 / ...).
# The draft is loaded alongside the target only when speculative decoding is
# enabled, and its size differs per drafter, so measure whichever is selected.
DRAFT_DIR="$MODEL_DIR/dspark-draft-${DRAFTER,,}"
DRAFT_BYTES=0
if [[ -d "$DRAFT_DIR" ]]; then
    DRAFT_BYTES=$(du -sbL "$DRAFT_DIR" 2>/dev/null | awk '{print $1}')
elif [[ "$SPEC_METHOD" != "none" ]]; then
    echo "WARNING: drafter '$DRAFTER' not found at $DRAFT_DIR" >&2
fi

# Target model footprint (measured once).
TARGET_BYTES=0
if [[ -d "$MODEL_DIR/tp1" ]]; then
    TARGET_BYTES=$(du -sb "$MODEL_DIR/tp1" 2>/dev/null | awk '{print $1}')
fi

# Model memory footprint. Measure the model directory on disk unless the
# caller supplied MODEL_BYTES. Add the draft model when speculative decoding
# is enabled (the draft is loaded alongside the target).
if [[ -z "${MODEL_BYTES:-}" ]]; then
    MODEL_BYTES=$TARGET_BYTES
    if [[ "$SPEC_METHOD" != "none" ]]; then
        MODEL_BYTES=$(( MODEL_BYTES + DRAFT_BYTES ))
    fi
fi

# Auto-size unless the caller pinned KV_CACHE_MEMORY_BYTES.
KV_AUTO_BYTES=0
if [[ -n "$MODEL_BYTES" && "$MODEL_BYTES" -gt 0 ]]; then
    KV_AUTO_BYTES=$(( AVAIL_MEM_BYTES - MODEL_BYTES - KV_OVERHEAD_BYTES - KV_RESERVE_BYTES ))
    # Clamp to a sane floor so a bad estimate cannot produce a negative value.
    if [[ "$KV_AUTO_BYTES" -lt $((1 * 1024 * 1024 * 1024)) ]]; then
        KV_AUTO_BYTES=$((1 * 1024 * 1024 * 1024))
    fi
fi

if [[ -n "${KV_CACHE_MEMORY_BYTES:-}" ]]; then
    KV_SOURCE="override"
else
    KV_CACHE_MEMORY_BYTES="$KV_AUTO_BYTES"
    KV_SOURCE="auto"
fi

echo "=== Configuration"
echo "  MODEL_DIR:          $MODEL_DIR"
echo "  DRAFTER:            $DRAFTER"
echo "  SPEC_METHOD:        $SPEC_METHOD"
echo "  CTX:                $CTX"
echo "  MAX_NUM_SEQS:       $MAX_NUM_SEQS"
echo "  IMAGE_NAME:         $IMAGE_NAME"
echo "  BASE_IMAGE:         $BASE_IMAGE"
echo "  REBUILD:            $REBUILD"
echo "  CLEAN_BASE:         $CLEAN_BASE"
echo "  INTERNET:           $INTERNET"
echo "--- Memory"
echo "  total RAM:          $(gib "$TOTAL_MEM_BYTES") GiB"
echo "  available RAM:      $(gib "$AVAIL_MEM_BYTES") GiB"
echo "  target model:       $(gib "$TARGET_BYTES") GiB"
echo "  drafter ($DRAFTER):        $(gib "$DRAFT_BYTES") GiB$([[ "$SPEC_METHOD" == "none" ]] && echo " (not loaded: SPEC_METHOD=none)")"
echo "  model footprint:    $(gib "$MODEL_BYTES") GiB"
echo "  KV overhead:        $(gib "$KV_OVERHEAD_BYTES") GiB"
echo "  KV reserve (free):  $(gib "$KV_RESERVE_BYTES") GiB"
echo "  KV cache ($KV_SOURCE): $(gib "$KV_CACHE_MEMORY_BYTES") GiB (${KV_CACHE_MEMORY_BYTES} bytes)"
echo ""

# --- Step 0: Build the image if needed --------------------------------------
if [[ "$REBUILD" == "1" || "$CLEAN_BASE" == "1" ]]; then
    echo "=== Rebuilding image from $BASE_IMAGE (REBUILD/CLEAN_BASE set)"
    FORCE=1 BASE_IMAGE="$BASE_IMAGE" OUT_IMAGE="$IMAGE_NAME" "$BUILD_SCRIPT"
elif ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
    echo "=== Image $IMAGE_NAME missing - building"
    BASE_IMAGE="$BASE_IMAGE" OUT_IMAGE="$IMAGE_NAME" "$BUILD_SCRIPT"
else
    echo "=== Using pre-baked image: $IMAGE_NAME"
fi
echo ""

# --- Step 1: network + offline mode -----------------------------------------
if [[ "$INTERNET" == "1" ]]; then
    export VLLM_SPARK_EXTRA_DOCKER_ARGS="${VLLM_SPARK_EXTRA_DOCKER_ARGS:-} -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 -e HF_HUB_DISABLE_TELEMETRY=0 -e HF_HUB_DISABLE_PROGRESS_BARS=0"
else
    docker network inspect dsv4-isolated >/dev/null 2>&1 || \
        docker network create --opt com.docker.network.bridge.enable_ip_masquerade=false dsv4-isolated
    export VLLM_SPARK_EXTRA_DOCKER_ARGS="${VLLM_SPARK_EXTRA_DOCKER_ARGS:-} --network dsv4-isolated -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1"
fi

# --- Step 2: speculative config ---------------------------------------------
case "$SPEC_METHOD" in
    dspark)
        case "$ADAPTIVE_VERIFICATION" in
            1|true|TRUE|yes|YES) ADAPTIVE_JSON=true ;;
            *) ADAPTIVE_JSON=false ;;
        esac
        SPEC_ARGS=(--speculative-config "{\"method\":\"dspark\",\"model\":\"$DSPARK_DRAFT_PATH_CONTAINER\",\"num_speculative_tokens\":$DSPARK_TOKENS,\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"standard\",\"attention_backend\":\"B12X\",\"enable_adaptive_verification\":$ADAPTIVE_JSON}")
        ;;
    suffix_gpu)
        SPEC_ARGS=(--speculative-config '{"method":"suffix_gpu","num_speculative_tokens":16,"suffix_gpu_use_cuda_graph":true}')
        ;;
    none)
        SPEC_ARGS=(--speculative-config 'null')
        ;;
    *)
        echo "ERROR: unknown SPEC_METHOD: $SPEC_METHOD" >&2
        exit 1
        ;;
esac
echo "=== Speculative method: $SPEC_METHOD"

# --- Step 3: run the recipe --------------------------------------------------
echo "=== Starting vLLM server"
PORT_ARGS=()
[[ "$INTERNET" == "0" ]] && PORT_ARGS=(-p 8000:8000)

# Precompile the long-prefill / DSA-indexer JIT shape in the background so the
# first real long-context request does not pay the Triton compile spike.
# WARMUP_LONG_PREFILL=0 skips it.  The warmup waits for the HTTP server itself.
if [ "${WARMUP_LONG_PREFILL:-1}" = "1" ]; then
    WARMUP_URL="${WARMUP_URL:-http://127.0.0.1:8000}" \
    WARMUP_CHARS="${WARMUP_CHARS:-900000}" \
        nohup "$SCRIPT_DIR/warmup_long_prefill.sh" > "$SCRIPT_DIR/.warmup_long_prefill.log" 2>&1 &
fi

"$RUN_RECIPE" "recipes/${RECIPE_NAME}" --solo --container "$IMAGE_NAME" \
    --max-model-len "$CTX" "${PORT_ARGS[@]}" \
    -v "$MODEL_DIR:/models/dsv4-vision:ro" \
    -- \
    --kv-cache-memory-bytes "$KV_CACHE_MEMORY_BYTES" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    "${SPEC_ARGS[@]}"
