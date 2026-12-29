#!/usr/bin/env bash
set -euo pipefail
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate d2st
cd /mnt/data/yanyi2025/lrc/code/D2ST-original-best-three-module
out=output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_TERMINAL_STATE
if test -e "$out"; then echo "Refusing to reuse output directory $out"; exit 2; fi
echo "Waiting for physical GPU 1"
while true; do
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 1 | tr -d ' %')
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d ' MiB')
  if test "$util" -lt 10 && test "$mem" -lt 1500; then break; fi
  sleep 60
done
echo "Starting terminal-state experiment at $(date -Is)"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python -u runs/run.py \
  --cfg config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_TERMINAL_STATE.yaml \
  2>&1 | tee "$out/console.log"
