#!/usr/bin/env bash
# run_diag.sh - stop dsvision-spark, wait for GPU free, drop page cache, then
# run the forward-context diagnostic (real weights, instanttensor, fast direct
# backend). This is a standalone bash process: it survives even if opencode is
# blocked while dsvision-spark is down.
set -u
DS4_DIR="${DS4_DIR:-$(d=$(dirname "$0"); while [ ! -d "$d/fix-vllm" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done; echo "$d")}"
OUT=$DS4_DIR/fix-vllm/results/diag_fwd.out
LOG=$DS4_DIR/fix-vllm/logs/diag_fwd.log
: > "$OUT"
: > "$LOG"

echo "[diag] stopping dsvision-spark" >&2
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
    echo "[diag] GPU free ${FREE} MiB" >&2
    break
  fi
  sleep 2
done

echo "[diag] running diagnostic (real weights, instanttensor)" >&2
# The container runs as root and shares the host kernel, so drop_caches inside the
# container frees the host's page cache. Keep reclaiming page cache during the
# run (the 105 GiB instanttensor checkpoint read would otherwise push unified
# memory over the 121 GiB pool).
docker run --rm --gpus all \
  -v ${HOME}/models/deepseek-v4-flash-vision-kalibrated-spark:/models/dsv4-vision:ro \
  -v $DS4_DIR:/ds4 \
  --entrypoint /bin/bash vllm-servetest:mods \
  -lc "export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:\$LD_LIBRARY_PATH; \
       export VLLM_EXL3_TOTAL_LAYERS=43; \
       export VLLM_EXL3_TRELLIS_ARENA=0; \
       export VLLM_EXL3_PREFETCH=off; \
       export VLLM_EXL3_MADV_AFTER_H2D=1; \
       (while true; do sleep 3; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true; done) & \
       CACHEDROP_PID=\$!; \
       python3 /ds4/fix-vllm/diag/patch_oproj.py /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/ops/o_proj.py; \
       python3 /ds4/fix-vllm/diag/diag_fwd.py > /ds4/fix-vllm/results/diag_fwd.out 2>&1; \
       RC=\$?; kill \$CACHEDROP_PID 2>/dev/null || true; exit \$RC"
DIAG_RC=$?
echo "[diag] diagnostic exit=$DIAG_RC" >&2
echo "DIAG_EXIT=$DIAG_RC" >> "$LOG"
echo "DIAG_DONE" >> "$LOG"
