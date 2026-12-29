#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate d2st
set -u
cfg=config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_MIDPOINT_STATE_GPU0.yaml
out=output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_MIDPOINT_STATE_GPU0
head=$(git rev-parse HEAD)
exec 9>"$(git rev-parse --git-path midpoint-gpu0.lock)"
flock -n 9 || exit 2
test ! -e "$out" && test ! -e "$out.queue.log" || exit 3
set -C
# The queue log is unique. Do not propagate noclobber to the training command.
exec >"$out.queue.log" 2>&1
set +C
trap 'rc=$?; echo "$(date -Is) EXIT=$rc"' EXIT
echo "$(date -Is) QUEUED $head on GPU 0"
idle=0
while (( idle < 2 )); do
    if stats=$(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) &&
       jobs=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits) &&
       [[ -z "$jobs" && "$stats" =~ ^([0-9]+),[[:space:]]*([0-9]+)$ ]] &&
       (( BASH_REMATCH[1] < 500 && BASH_REMATCH[2] < 10 )); then
        idle=$((idle+1))
    else
        idle=0
    fi
    echo "$(date -Is) GPU0 MiB,util=$stats consecutive_idle=$idle"
    if (( idle < 2 )); then sleep 30; fi
done
test "$(git rev-parse HEAD)" = "$head"
git diff --quiet HEAD -- models runs config datasets utils
if pgrep -af "^[^ ]*python[^ ]* .*runs/run[.]py.*$cfg"; then exit 4; fi
mkdir "$out"
echo "$(date -Is) START"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -u runs/run.py --cfg "$cfg" 2>&1 | tee "$out/console.log"
test -s "$out/checkpoints/checkpoint_best.pyth"
for shot in 1 5; do
    test "$(wc -l < "$out/predictions.${shot}shot.tsv")" -eq 50001
done
grep -q 'Finish running with config' "$out/console.log"
echo "$(date -Is) COMPLETE"
