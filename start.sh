#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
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
#   GPU_MEMORY_UTILIZATION  KV/memory budget when KV_MODE=gpu (default: 0.94)
#   KV_MODE                 explicit (default) | gpu
#   KV_FIXED_OVERHEAD_BYTES fixed KV reserve in bytes (default: ~2.68 GiB)
#   KV_BYTES_PER_TOKEN      explicit KV bytes/token/seq (default: 3436)
#   MAX_NUM_SEQS            default 2
#   MODEL_BYTES             model memory footprint (default: measured from disk)
#   SPEC_METHOD             dspark (default) | suffix_gpu | none
#   DRAFTER                 draft model selector: K128-PERSTAGE (default) | K96-PERSTAGE | K64-PERSTAGE
#   BASE_IMAGE, IMAGE_NAME, REBUILD, CLEAN_BASE, CTX, INTERNET
#   MOD_PROFILE             mod profile for a rebuild (default: sparkinfmoe,
#                           the production configuration, matching the default
#                           IMAGE_NAME)
set -euo pipefail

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
IMAGE_NAME="${IMAGE_NAME:-vllm-node-dsv4-b12x-sparkinfmoe:latest}"
BASE_IMAGE="${BASE_IMAGE:-vllm-node-b12x:latest}"
REBUILD="${REBUILD:-0}"
CLEAN_BASE="${CLEAN_BASE:-0}"
# The image name above is the sparkinfmoe variant, so a rebuild must use the
# matching mod profile. The build script's default is also sparkinfmoe (the
# production configuration), so no override is needed unless you want a
# different profile (e.g. lean for the minimal subset).
MOD_PROFILE="${MOD_PROFILE:-sparkinfmoe}"
BUILD_SCRIPT="${SCRIPT_DIR}/fix-vllm/scripts/build-dsv4-image.sh"
RUN_RECIPE="${RUN_RECIPE:-${HOME}/Applications/spark-vllm-docker/run-recipe.sh}"

MODEL_DIR="${MODEL_DIR:-${HOME}/models/deepseek-v4-flash-vision-kalibrated-spark}"

# --- Verify the model is installed ------------------------------------------
# The target pack (tp1/config.json) must be present. If not, tell the user to
# run install.sh first, or download the model manually from Hugging Face.
if [[ ! -f "$MODEL_DIR/tp1/config.json" ]]; then
    echo "ERROR: model not found at $MODEL_DIR." >&2
    echo "Run ./install.sh <MODEL_DIR> first to install the model, or download it manually from:" >&2
    echo "  https://huggingface.co/erlendboe/DeepSeek-V4-Flash-Vision-Exp-ablit-EXL3-Kalibrated-perstage" >&2
    echo "into a directory, then set MODEL_DIR to that directory." >&2
    exit 1
fi

DRAFTER="${DRAFTER:-K128-PERSTAGE}"
DSPARK_TOKENS="${DSPARK_TOKENS:-5}"
ADAPTIVE_VERIFICATION="${ADAPTIVE_VERIFICATION:-0}"
DSPARK_DRAFT_PATH_CONTAINER="/models/dsv4-vision/dspark-draft-${DRAFTER,,}"
# 262144 matches the old server's max-model-len (the value we are matching).
# The KV sizing below gives ~5 GiB at this context (headroom above the ~4.5
# GiB the true-432 path actually needs). 350k stays under ~6 GiB on this host.
CTX="${CTX:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.94}"
KV_MODE="${KV_MODE:-explicit}"
# Native nvfp4_ds_mla ("true 432") KV sizing. vLLM sizes the pool as a fixed
# sliding-window / indexer reserve plus a per-token cost for the compressed
# MLA + indexer caches. A bare CTX * seqs * bytes/token formula omits that
# fixed reserve, so it under-sizes short contexts (the engine then refuses to
# start with "estimated maximum model length is N").
#
# The requirement is only "enough so the server starts" (the startup check is
# gated on a single request at max_model_len), so size to that need with a
# small ~5% margin rather than the earlier ~20% over-provision. Calibrated
# against the engine's own max_memory_usage_bytes (needs 2.84 GiB @ 50000,
# 3.0 GiB @ 100000) this lands at ~2.98-3.0 GiB @ 50000 (+5%) while still
# sitting just under the proven 4.5 GiB @ 262144 x 2. KV pages are lazily
# allocated, so any spare reservation costs no physical memory until used:
#   fixed reserve ~2.68 GiB + 3436 B/token/seq
# (padded-584 used 131072 B/token; true 432 is far more token-efficient.)
KV_FIXED_OVERHEAD_BYTES="${KV_FIXED_OVERHEAD_BYTES:-2877626790}"  # ~2.68 GiB
KV_BYTES_PER_TOKEN="${KV_BYTES_PER_TOKEN:-3436}"

RECIPE_NAME="${RECIPE_NAME:-dsv4-432.yaml}"

# NOTE: stopping any running server is done manually. The memory below is
# sampled as-is; stop the current server first if you want the KV cache sized
# from all available RAM.

# --- KV cache sizing ---------------------------------------------------------
# Prefer vLLM memory profiling (`--gpu-memory-utilization`) after the model is
# loaded.  Explicit `--kv-cache-memory-bytes` skips profiling and easily
# overcommits unified memory, so it is opt-in via KV_CACHE_MEMORY_BYTES.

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

# Draft model footprint for the selected drafter (K128 / K96 / K64 per-stage).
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

if [[ -n "${KV_CACHE_MEMORY_BYTES:-}" ]]; then
    KV_SOURCE="override"
elif [[ "$KV_MODE" == "gpu" ]]; then
    KV_SOURCE="gpu-profiled"
else
    KV_CACHE_MEMORY_BYTES=$(( KV_FIXED_OVERHEAD_BYTES + CTX * MAX_NUM_SEQS * KV_BYTES_PER_TOKEN ))
    KV_SOURCE="ctx-derived"
fi
if [[ "$KV_SOURCE" == "gpu-profiled" ]]; then
    KV_DISPLAY="vLLM-profiled at gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
else
    KV_DISPLAY="$(gib "$KV_CACHE_MEMORY_BYTES") GiB (${KV_CACHE_MEMORY_BYTES} bytes)"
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
echo "  GPU memory util:    ${GPU_MEMORY_UTILIZATION}"
echo "  KV cache ($KV_SOURCE): $KV_DISPLAY"
echo ""

# --- Step 0: Build the image if needed --------------------------------------
# A build needs the BASE_IMAGE to be present locally. If it is missing, tell the
# user how to obtain it instead of failing with a cryptic docker error.
BUILD_NEEDED=0
if [[ "$REBUILD" == "1" || "$CLEAN_BASE" == "1" ]]; then
    BUILD_NEEDED=1
elif ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
    BUILD_NEEDED=1
fi

if [[ "$BUILD_NEEDED" == "1" ]]; then
    if ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
        echo "ERROR: base image $BASE_IMAGE not found in docker." >&2
        echo "(spark-vllm-docker b12x docker image not found, please execute build-and-copy.sh --exp-b12x)" >&2
        exit 1
    fi
    if [[ "$REBUILD" == "1" || "$CLEAN_BASE" == "1" ]]; then
        echo "=== Rebuilding image from $BASE_IMAGE (REBUILD/CLEAN_BASE set, profile: $MOD_PROFILE)"
        FORCE=1 MOD_PROFILE="$MOD_PROFILE" BASE_IMAGE="$BASE_IMAGE" OUT_IMAGE="$IMAGE_NAME" "$BUILD_SCRIPT"
    else
        echo "=== Image $IMAGE_NAME missing - building (profile: $MOD_PROFILE)"
        MOD_PROFILE="$MOD_PROFILE" BASE_IMAGE="$BASE_IMAGE" OUT_IMAGE="$IMAGE_NAME" "$BUILD_SCRIPT"
    fi
else
    echo "=== Using pre-baked image: $IMAGE_NAME"
fi
echo ""

# --- Step 1: network + offline mode -----------------------------------------
if [[ "$INTERNET" == "1" ]]; then
    export VLLM_SPARK_EXTRA_DOCKER_ARGS="${VLLM_SPARK_EXTRA_DOCKER_ARGS:-} --oom-score-adj 1000 -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 -e HF_HUB_DISABLE_TELEMETRY=0 -e HF_HUB_DISABLE_PROGRESS_BARS=0"
else
    docker network inspect dsv4-isolated >/dev/null 2>&1 || \
        docker network create --opt com.docker.network.bridge.enable_ip_masquerade=false dsv4-isolated
    export VLLM_SPARK_EXTRA_DOCKER_ARGS="${VLLM_SPARK_EXTRA_DOCKER_ARGS:-} --oom-score-adj 1000 --network dsv4-isolated -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1"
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
KV_ARGS=()
if [[ "$KV_SOURCE" == "gpu-profiled" ]]; then
    KV_ARGS=(--gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
else
    KV_ARGS=(--kv-cache-memory-bytes "$KV_CACHE_MEMORY_BYTES")
fi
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

# Kill the container before unified memory exhausts so a load OOM cannot take
# down the desktop/session with a global OOM. RAMWATCH=0 disables it.
if [[ "${RAMWATCH:-1}" == "1" ]]; then
    # 1000 MB gives the host/opencode headroom to survive even if a run
    # balloons; 2048 MB fired during normal post-load page-cache dips and
    # killed healthy servers. The container is the OOM victim either way
    # (--oom-score-adj 1000), so this only shortens how close we cut it.
    RAMWATCH_FLOOR_MB="${RAMWATCH_FLOOR_MB:-800}"
    RAMWATCH_INTERVAL="${RAMWATCH_INTERVAL:-1}"
    RAMWATCH_SAMPLES="${RAMWATCH_SAMPLES:-2}"
    nohup "$SCRIPT_DIR/ramwatch.sh" "vllm_node" \
        "$RAMWATCH_FLOOR_MB" "$RAMWATCH_INTERVAL" "$RAMWATCH_SAMPLES" \
        > "$SCRIPT_DIR/.ramwatch.log" 2>&1 &
    echo "=== RAM watchdog: kill vllm_node below ${RAMWATCH_FLOOR_MB} MB MemAvailable (log: .ramwatch.log)"
fi

"$RUN_RECIPE" "$SCRIPT_DIR/${RECIPE_NAME}" --solo --container "$IMAGE_NAME" \
    --max-model-len "$CTX" "${PORT_ARGS[@]}" \
    -v "$MODEL_DIR:/models/dsv4-vision:ro" \
    -- \
    "${KV_ARGS[@]}" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    "${SPEC_ARGS[@]}"
