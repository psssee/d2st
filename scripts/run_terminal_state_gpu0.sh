#!/usr/bin/env bash
set -euo pipefail
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate d2st
cd /mnt/data/yanyi2025/lrc/code/D2ST-original-best-three-module
out=output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_TERMINAL_STATE_GPU0
if test -e "$out/checkpoints/checkpoint_best.pyth"; then echo "Refusing to reuse completed output $out"; exit 2; fi
while true; do
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 0 | tr -d ' %')
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' MiB')
  if test "$util" -lt 10 && test "$mem" -lt 1500; then break; fi
  sleep 30
done
echo "Starting terminal-state GPU0 experiment at $(date -Is)"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -u runs/run.py   --cfg config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_TERMINAL_STATE_GPU0.yaml   2>&1 | tee "$out/console.log"
