#!/bin/bash
# start_test.sh - Launch the NEW b12x vLLM (with DSpark draft) in the foreground
# so logs stream to the terminal. Stops the old dsvision-spark first (GPU can
# only hold one vLLM at a time).
#
# Usage:  ./start_test.sh
#   SPEC_METHOD=dspark|suffix_gpu  ./start_test.sh   (default: dspark)
#   CTX=200000  ./start_test.sh                      (default: 200000)

# LEGACY: kept for reference; prefer ../../start.sh (canonical launcher).
set -euo pipefail
DS4_DIR="${DS4_DIR:-$(d=$(dirname "$0"); while [ ! -d "$d/fix-vllm" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done; echo "$d")}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# --- Configuration -----------------------------------------------------------
MODEL_DIR="${MODEL_DIR:-${HOME}/models/deepseek-v4-flash-vision-kalibrated-spark}"
DRAFTER="${DRAFTER:-K96}"
BACKEND="${BACKEND:-B12X}"
IMAGE="${IMAGE:-vllm-node-b12x}"
LOAD_FORMAT="${LOAD_FORMAT:-instanttensor}"
DSPARK_DRAFT_PATH_CONTAINER="/models/dsv4-vision/dspark-draft-${DRAFTER,,}"
CTX="${CTX:-200000}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
SPEC_METHOD="${SPEC_METHOD:-dspark}"

# KV cache memory budget
KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-6442450944}"

echo "=== Configuration"
echo "  MODEL_DIR:           $MODEL_DIR"
echo "  DRAFTER:             $DRAFTER"
echo "  SPEC_METHOD:         $SPEC_METHOD"
echo "  CTX:                 $CTX"
echo "  MAX_NUM_SEQS:        $MAX_NUM_SEQS"
echo "  KV_CACHE_MEMORY:     $KV_CACHE_MEMORY_BYTES"
echo ""

# --- Build the speculative config --------------------------------------------
case "$SPEC_METHOD" in
    dspark)
        SPEC_CONFIG='{"method":"dspark","model":"'"$DSPARK_DRAFT_PATH_CONTAINER"'","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"standard","attention_backend":"B12X","enable_adaptive_verification":true}'
        ;;
    suffix_gpu)
        SPEC_CONFIG='{"method":"suffix","num_speculative_tokens":16}'
        ;;
    none)
        SPEC_CONFIG='null'
        ;;
    *)
        echo "ERROR: unknown SPEC_METHOD: $SPEC_METHOD" >&2
        exit 1
        ;;
esac

# --- Stop the old server (GPU can only hold one vLLM) ------------------------
echo "=== Stopping old dsvision-spark"
docker rm -f dsvision-spark >/dev/null 2>&1 || true
BPID=$(ss -tlnp 2>/dev/null | grep ':8000' | grep -oP 'pid=\K[0-9]+' | head -1 || true)
if [ -n "$BPID" ]; then
    echo "--- killing old :8000 listener (pid $BPID)"
    kill "$BPID" >/dev/null 2>&1 || true
fi

# --- Launch the new vLLM in the FOREGROUND (logs stream to this terminal) ---
echo "=== Starting new vLLM (foreground; Ctrl-C to stop)"
docker run --rm --gpus all \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1 \
  -v "$MODEL_DIR:/models/dsv4-vision:ro" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_EXL3_MODEL_DIR=/models/dsv4-vision/tp1 \
  -e VLLM_DEBUG_MAPPING=1 -e VLLM_EXL3_LOG_MARKERS=1 \
  -e VLLM_USE_AOT_COMPILE=0 -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  -e KV_FP8_ROPE=0 \
  -e VLLM_DSV4_PADDED_NVFP4=0 \
  -e VLLM_USE_B12X_MHC=1 \
  -e VLLM_USE_B12X_MOE=1 \
  -e VLLM_USE_B12X_SPARSE_INDEXER=1 \
  -e VLLM_USE_B12X_WO_PROJECTION=1 \
  -e VLLM_USE_B12X_FP8_GEMM=1 \
  -e B12X_MOE_FORCE_A8=1 \
  -e B12X_MOE_FORCE_A16=0 \
  -e B12X_MHC_MAX_TOKENS=16384 \
  -p 8000:8000 \
  "$IMAGE" \
  -c "vllm serve /models/dsv4-vision/tp1 \
      --served-model-name deepseek-v4-flash-vision-exp \
      --trust-remote-code \
      --tensor-parallel-size 1 \
      --kv-cache-dtype ${KV_CACHE_DTYPE:-fp8} \
      --block-size 256 \
      --max-model-len $CTX \
      --max-num-seqs $MAX_NUM_SEQS \
      --max-num-batched-tokens 4096 \
      --kv-cache-memory-bytes $KV_CACHE_MEMORY_BYTES \
      --enable-prefix-caching \
      --async-scheduling \
      --no-scheduler-reserve-full-isl \
      --enable-chunked-prefill \
      --skip-mm-profiling \
      --limit-mm-per-prompt '{\"image\": 8}' \
      --tokenizer-mode deepseek_v4 \
      --tool-call-parser deepseek_v4 \
      --enable-auto-tool-choice \
      --reasoning-parser deepseek_v4 \
      --enable-prompt-tokens-details \
      --enable-force-include-usage \
      --enable-request-id-headers \
      --default-chat-template-kwargs.thinking=true \
      --default-chat-template-kwargs.reasoning_effort=max \
      --moe-backend ${MOE_BACKEND:-b12x} \
      --linear-backend ${LINEAR_BACKEND:-b12x} \
      --load-format $LOAD_FORMAT \
      --attention-backend $BACKEND \
      --max-cudagraph-capture-size 6 \
      --cudagraph-capture-sizes 6 \
      --compilation-config '{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"custom_ops\":[\"all\"]}' \
      --disable-custom-all-reduce \
      --long-prefill-token-threshold 4096 \
      --mm-encoder-attn-backend TORCH_SDPA \
      --speculative-config '$SPEC_CONFIG'"
