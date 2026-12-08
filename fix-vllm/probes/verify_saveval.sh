#!/usr/bin/env bash
# verify_save.sh - stop dsvision-spark, wait for GPU free, then run the
# _save_draft naming probe in the NEW vLLM (vllm-servetest:mods) in one go.
# This avoids repeatedly restarting dsvision-spark.
set -u
DS4_DIR="${DS4_DIR:-$(d=$(dirname "$0"); while [ ! -d "$d/fix-vllm" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done; echo "$d")}"
OUT=$DS4_DIR/fix-vllm/results/verify_saveval.out
LOG=$DS4_DIR/fix-vllm/logs/verify_saveval.log
: > "$OUT"
: > "$LOG"

echo "[verify] stopping dsvision-spark" >&2
pkill -9 -f "VLLM::EngineCore" 2>/dev/null || true
pkill -9 -f "vllm.entrypoints.cli.main serve" 2>/dev/null || true
docker kill dsvision-spark 2>/dev/null || true
sleep 3

# Wait for GPU to be free (compute-apps based).
TOTAL_MIB="${GPU_TOTAL_MIB:-123904}"
for i in $(seq 1 300); do
  USED=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END {print s+0}')
  FREE=$((TOTAL_MIB - USED))
  if [ "$FREE" -gt 100000 ]; then
    echo "[verify] GPU free ${FREE} MiB" >&2
    break
  fi
  sleep 2
done

echo "[verify] running probe in new vLLM" >&2
docker run --rm --gpus all \
  -v ${HOME}/models/deepseek-v4-flash-vision-kalibrated-spark:/models/dsv4-vision:ro \
  -v $DS4_DIR:/ds4 \
  --entrypoint /bin/bash vllm-servetest:mods \
  -lc "export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:\$LD_LIBRARY_PATH; \
       export VLLM_EXL3_TOTAL_LAYERS=43; \
       export VLLM_EXL3_MODEL_DIR=/models/dsv4-vision/tp1; \
       export VLLM_EXL3_TRELLIS_ARENA=0; \
       export VLLM_EXL3_PREFETCH=off; \
       export VLLM_EXL3_MADV_AFTER_H2D=1; \
       export INSTANTTENSOR_BACKEND=BUFFERED; \
       export HF_HUB_OFFLINE=1; \
       export TRANSFORMERS_OFFLINE=1; \
       export DISPLAY_KV_ENABLED=1; \
       export VLLM_DEBUG_MAPPING=1; \
       export VLLM_EXL3_LOG_MARKERS=1; \
       export DISPLAY_KV_SKIP_PINS=1; \
       export DISPLAY_KV_MIN_TOTAL_BYTES=3603526656; \
       export DISPLAY_KV_MAX_ORDINARY_BYTES=2798220288; \
       export MASTER_ADDR=127.0.0.1; \
       export MASTER_PORT=12345; \
       python3 /ds4/fix-vllm/probes/patch_dspark.py; \
       (while true; do sleep 3; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true; done) & \
       CACHEDROP_PID=\$!; \
       cd /ds4/fix-vllm/probes && python3 probe_save_values.py > /ds4/fix-vllm/results/verify_saveval.out 2>&1; \
       RC=\$?; kill \$CACHEDROP_PID 2>/dev/null || true; exit \$RC"
VERIFY_RC=$?
echo "[verify] probe exit=$VERIFY_RC" >&2
echo "VERIFY_EXIT=$VERIFY_RC" >> "$LOG"
echo "VERIFY_DONE" >> "$LOG"
