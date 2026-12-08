#!/bin/bash
# Monitor GPU memory usage every 2s, log to file
while true; do
  nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END {print s+0}' >> /tmp/opencode/gpu_mon.log
  sleep 2
done
