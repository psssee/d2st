#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate d2st
set -u
out=output/SSv2_Full_RELATIVE_PATCH_VAL_GPU0
cfg=config/ssv2_full/ViT_SSv2_full_RELATIVE_PATCH_VAL_GPU0.yaml
exec 9>"$(git rev-parse --git-path relative-patch-val.lock)"
flock -n 9 || exit 2
test ! -e "$out"
test ! -e "$out.queue.log"
set -C
exec >"$out.queue.log" 2>&1
set +C
trap 'rc=$?; echo "$(date -Is) EXIT=$rc"' EXIT
revision=$(git rev-parse HEAD)
echo "$(date -Is) QUEUED $revision"
while true; do
    if stats=$(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) &&
       jobs=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits) &&
       [[ -z "$jobs" && "$stats" =~ ^([0-9]+),[[:space:]]*([0-9]+)$ ]] &&
       (( BASH_REMATCH[1] < 500 && BASH_REMATCH[2] < 10 )); then
        break
    fi
    echo "$(date -Is) GPU 0 busy $stats"
    sleep 30
done
test "$(git rev-parse HEAD)" = "$revision"
git diff --quiet HEAD -- models runs config datasets utils
test ! -e "$out"
echo "$(date -Is) START"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -u runs/relative_patch_val.py --cfg "$cfg"
test -s "$out/summary.json"
echo "$(date -Is) COMPLETE"
