#!/usr/bin/env bash
# GPU model, VRAM, compute capability, and who is using it right now.
set -euo pipefail
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,compute_cap,driver_version --format=csv
echo "--- compute processes on GPU ---"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  ps -o pid=,user=,etime=,cmd= -p "$pid" 2>/dev/null | cut -c1-160 || true
done
echo "--- logged-in users ---"; who || true
