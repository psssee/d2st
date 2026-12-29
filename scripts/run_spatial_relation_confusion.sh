#!/usr/bin/env bash
set -euo pipefail
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate d2st
cd /mnt/data/yanyi2025/lrc/code/D2ST-original-best-three-module
base_ckpt=output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION_WITHOUT_CROSS_ATTENTION/checkpoints/checkpoint_best.pyth
hard_ckpt=output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_HARD_EPISODE_PAIRS/checkpoints/checkpoint_best.pyth
base_out=output/SSv2_Full_SPATIAL_RELATION_CONFUSION_DIAGNOSTIC/baseline_retry3
hard_out=output/SSv2_Full_SPATIAL_RELATION_CONFUSION_DIAGNOSTIC/hard_pairs_retry3
for target in "$base_out" "$hard_out"; do
  if test -e "$target"; then echo "Refusing to overwrite existing output: $target"; exit 2; fi
done
test -s "$base_ckpt" || { echo "Missing baseline checkpoint: $base_ckpt"; exit 3; }
test -s "$hard_ckpt" || { echo "Missing hard-pair checkpoint: $hard_ckpt"; exit 4; }
mkdir -p "$(dirname "$base_out")"
echo "Waiting for physical GPU 1 to become idle"
while true; do
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 0 | tr -d ' %')
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' MiB')
  if test "$util" -lt 10 && test "$mem" -lt 1500; then break; fi
  sleep 60
done
run_one() {
  label=$1; checkpoint=$2; out=$3
  mkdir -p "$out"
  echo "Starting $label at $(date -Is)"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -u runs/run.py     --cfg config/ssv2_full/ViT_SSv2_full_SPATIAL_RELATION_CONFUSION_DIAGNOSTIC.yaml     TRAIN.ENABLE false     TEST.CHECKPOINT_FILE_PATH "$checkpoint"     OUTPUT_DIR "$out"     TEST.CONFUSION_FILE "$out/confusion"     2>&1 | tee "$out/console.log"
  echo "Finished $label at $(date -Is)"
}
run_one baseline "$base_ckpt" "$base_out"
while true; do
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 0 | tr -d ' %')
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' MiB')
  if test "$util" -lt 10 && test "$mem" -lt 1500; then break; fi
  sleep 60
done
run_one hard_pairs "$hard_ckpt" "$hard_out"
