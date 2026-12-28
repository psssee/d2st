#!/usr/bin/env bash
# Run from the project root inside an activated d2st environment.
set -euo pipefail
cfg=config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_HARD_EPISODE_PAIRS.yaml
out=output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_HARD_EPISODE_PAIRS
expected=${1:?provide the training commit}
check_worktree() {
    [[ $(git branch --show-current) == codex/hard-episode-pair-curriculum ]]
    [[ $(git rev-parse HEAD) == "$expected" ]]
    git diff --quiet HEAD -- datasets models runs config utils
    [[ -f "$cfg" && ! -e "$out/console.log" && ! -e "$out/train.log" && ! -e "$out/test.log" ]]
    [[ -z $(find "$out/checkpoints" -type f -print -quit) ]]
    if pgrep -af "^([^ ]*/)?python[^ ]* .*runs/run.py.*$cfg"; then
        echo "Config already active"
        exit 1
    fi
}
gpu_idle() {
    local used active
    used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
    active=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader) || return 1
    [[ "$used" =~ ^[0-9]+$ && "$used" -lt 500 && -z "$active" ]]
}
[[ "${CONDA_DEFAULT_ENV:-}" == d2st ]]
mkdir -p "$out/checkpoints"
exec 9>"$out/.launch.lock"
flock -n 9 || exit 1
check_worktree
set -C
printf 'Waiting for GPU 1 at %s, commit %s\n' "$(date -Is)" "$expected" > "$out/queue.log"
idle=0
while (( idle < 3 )); do
    if gpu_idle; then idle=$((idle+1)); else idle=0; fi
    if (( idle < 3 )); then sleep 30; fi
done
check_worktree
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
nvidia-smi -i 1 --query-gpu=index,uuid,memory.used --format=csv >> "$out/queue.log"
printf 'Starting at %s\n' "$(date -Is)" >> "$out/queue.log"
set +e
python -u runs/run.py --cfg "$cfg" 2>&1 | tee "$out/console.log"
codes=("${PIPESTATUS[@]}")
set -e
printf '%s\n' "${codes[0]}" > "$out/exit_code.txt"
printf 'Finished at %s, python=%s tee=%s\n' "$(date -Is)" "${codes[0]}" "${codes[1]}" >> "$out/queue.log"
python "$out/summarize.py" > "$out/summary.json"
exit "${codes[0]}"
