#!/usr/bin/env bash
# Run ONE matched experiment in a dedicated d2st tmux window. Never wait for a GPU.
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate d2st
set -u
case "${1:-}" in
    D) run=D_DUAL ;;
    B) run=B_FUSED ;;
    C) run=C_TRAIN_ONLY ;;
    *) echo "Usage: $0 D|B|C [--check]" >&2; exit 2 ;;
esac
cfg="config/ssv2_full/ViT_SSv2_full_L3_${run}_VAL18.yaml"
out="output/SSv2_Full_L3_${run}_VAL18"
python -m py_compile datasets/base/{base_dataset,few_shot_dataset}.py models/base/{adapter,l3_relation}.py runs/{train_net_few_shot,test_net_few_shot,state_diagnostics}.py tests/check_l3_train_only.py
python - "$cfg" "$out" <<'PY'
import sys
import yaml
from pathlib import Path
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
assert cfg["OUTPUT_DIR"] == sys.argv[2] and cfg["CUDA_VISIBLE_DEVICES"] == "0"
assert cfg["TRAIN"]["ENABLE"] and cfg["TEST"]["ENABLE"] and not cfg["TRAIN"]["AUTO_RESUME"]
assert cfg["TRAIN"]["SELECTION_SPLIT"] == "val" and cfg["TEST"]["SHOT"] == [1, 5]
PY
if [[ $# == 2 && "$2" == --check ]]; then
    CUDA_VISIBLE_DEVICES='' python -u tests/check_l3_train_only.py --cfg "$cfg"
    exit 0
fi
[[ $# == 1 ]] || exit 2
exec 9>"$(git rev-parse --git-path l3-val18-gpu0.lock)"
flock -n 9 || { echo 'GPU 0 comparison already active' >&2; exit 3; }
git diff --quiet HEAD -- models runs config datasets utils scripts
[[ ! -e "$out" && ! -e "$out.queue.log" ]] || { echo "Output already exists: $out" >&2; exit 4; }
tmux ls
if pgrep -af "^[^ ]*python[^ ]* .*runs/run[.]py.*$cfg"; then exit 5; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
nvidia-smi
for pass in 1 2; do
    jobs=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
    stats=$(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    if [[ -n "$jobs" || ! "$stats" =~ ^([0-9]+),[[:space:]]*([0-9]+)$ ]] ||
       (( BASH_REMATCH[1] >= 500 || BASH_REMATCH[2] >= 10 )); then
        echo "GPU 0 busy or unavailable. Nothing launched." >&2
        exit 6
    fi
    if [[ "$pass" == 1 ]]; then sleep 4; fi
done
mkdir -p output
mkdir "$out"
set -C
exec >"$out.queue.log" 2>&1
set +C
trap 'rc=$?; echo "$(date -Is) EXIT=$rc"' EXIT
echo "$(date -Is) START $(git rev-parse HEAD) $cfg"
python -u runs/run.py --cfg "$cfg" 2>&1 | tee "$out/console.log"
test -s "$out/checkpoints/checkpoint_best.pyth"
for shot in 1 5; do
    test "$(wc -l < "$out/predictions.${shot}shot.tsv")" -eq 50001
    test "$(wc -l < "$out/confusion.${shot}shot.all.tsv")" -eq 553
done
test "$(grep -c 'Selection split=val task=.*after_update=True' "$out/train.log")" -eq 3
grep -q 'Finish running with config' "$out/console.log"
echo "$(date -Is) COMPLETE"
