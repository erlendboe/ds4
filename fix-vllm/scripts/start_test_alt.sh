#!/bin/bash
# start_test_alt.sh - Launch the NEW b12x vLLM on port 8001 WITHOUT stopping
# the old dsvision-spark (which is the model used by opencode on :8000).
# LEGACY: kept for reference; prefer ../../start.sh (canonical launcher).
set -euo pipefail
DS4_DIR="${DS4_DIR:-$(d=$(dirname "$0"); while [ ! -d "$d/fix-vllm" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done; echo "$d")}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
MODEL_DIR="${MODEL_DIR:-${HOME}/models/deepseek-v4-flash-vision-kalibrated-spark}"
DRAFTER="${DRAFTER:-K96}"
BACKEND="${BACKEND:-B12X}"
IMAGE="${IMAGE:-vllm-node-b12x}"
LOAD_FORMAT="${LOAD_FORMAT:-instanttensor}"
DSPARK_DRAFT_PATH_CONTAINER="/models/dsv4-vision/dspark-draft-${DRAFTER,,}"
CTX="${CTX:-200000}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
SPEC_METHOD="${SPEC_METHOD:-none}"
KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-6442450944}"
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
    *) echo "ERROR: unknown SPEC_METHOD: $SPEC_METHOD" >&2; exit 1 ;;
esac
echo "=== Starting new vLLM on :8001 (old dsvision-spark stays on :8000)"
docker rm -f b12x-test >/dev/null 2>&1 || true
docker run -d --name b12x-test --gpus all \
  --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -v "$MODEL_DIR:/models/dsv4-vision:ro" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_EXL3_MODEL_DIR=/models/dsv4-vision/tp1 \
  -e VLLM_DEBUG_MAPPING=1 -e VLLM_EXL3_LOG_MARKERS=1 \
  -e VLLM_USE_AOT_COMPILE=0 -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  -e KV_FP8_ROPE=0 -e VLLM_DSV4_PADDED_NVFP4=0 \
  -e VLLM_USE_B12X_MHC=1 -e VLLM_USE_B12X_MOE=1 -e VLLM_USE_B12X_SPARSE_INDEXER=1 \
  -e VLLM_USE_B12X_WO_PROJECTION=1 -e VLLM_USE_B12X_FP8_GEMM=1 \
  -e B12X_MOE_FORCE_A8=1 -e B12X_MOE_FORCE_A16=0 \
  -e B12X_MHC_MAX_TOKENS=16384 \
  -p 8001:8000 \
  "$IMAGE" \
  -c "vllm serve /models/dsv4-vision/tp1 \
      --served-model-name deepseek-v4-flash-vision-exp \
      --trust-remote-code --tensor-parallel-size 1 \
      --kv-cache-dtype ${KV_CACHE_DTYPE:-fp8} \
      --block-size 256 --max-model-len $CTX --max-num-seqs $MAX_NUM_SEQS \
      --max-num-batched-tokens 4096 \
      --kv-cache-memory-bytes $KV_CACHE_MEMORY_BYTES \
      --enable-prefix-caching --async-scheduling --no-scheduler-reserve-full-isl \
      --enable-chunked-prefill --skip-mm-profiling \
      --limit-mm-per-prompt '{\"image\": 8}' \
      --tokenizer-mode deepseek_v4 --tool-call-parser deepseek_v4 \
      --enable-auto-tool-choice --reasoning-parser deepseek_v4 \
      --enable-prompt-tokens-details --enable-force-include-usage \
      --enable-request-id-headers \
      --default-chat-template-kwargs.thinking=true \
      --default-chat-template-kwargs.reasoning_effort=max \
      --moe-backend ${MOE_BACKEND:-b12x} \
      --linear-backend ${LINEAR_BACKEND:-b12x} \
      --load-format $LOAD_FORMAT \
      --attention-backend $BACKEND \
      --max-cudagraph-capture-size 6 --cudagraph-capture-sizes 6 \
      --compilation-config '{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"custom_ops\":[\"all\"]}' \
      --disable-custom-all-reduce \
      --long-prefill-token-threshold 4096 \
      --mm-encoder-attn-backend TORCH_SDPA \
      --speculative-config '$SPEC_CONFIG'"
