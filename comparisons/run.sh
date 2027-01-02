#!/usr/bin/env bash
set -euo pipefail
export PATH=/mnt/data/conda_envs/yanyi2025/D2ST-Adapter/bin:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
cfg=${1:?Pass a fresh complete YAML}
python -m py_compile comparisons/{extract,evaluate}.py
root=$(python -c 'import sys,yaml; c=yaml.safe_load(open(sys.argv[1])); assert c["TEST"]["ENABLE"] and c["TRAIN"]["NUM_TRAIN_TASKS"]==0 and not c["TRAIN"]["AUTO_RESUME"];print(c["OUTPUT_DIR"])' "$cfg")
[[ "$root" == /mnt/data/yanyi2025/lrc/code/comparison_results/* && ! -e "$root" ]]
tmux ls || true
nvidia-smi
ps -C python,python3 -o pid,comm || true
[[ -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)" ]]
[[ $(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader,nounits) -lt 70 ]]
mkdir "$root"
git rev-parse HEAD > "$root/revision.txt"
cp "$cfg" "$root/config.yaml"
run_guarded() {
    local stage=$1 pid temp paused=0
    python -u "comparisons/$stage.py" "$cfg" > "$root/$stage.log" 2>&1 &
    pid=$!
    trap 'kill -CONT "$pid" 2>/dev/null || true; kill -TERM "$pid" 2>/dev/null || true' EXIT
    while kill -0 "$pid" 2>/dev/null; do
        temp=$(timeout 5 nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader,nounits) || temp=unknown
        echo "$(date -Is) $stage $temp" >> "$root/temperature.log"
        if [[ ! $temp =~ ^[0-9]+$ ]] || (( temp >= 86 )); then
            echo "STOP GPU0 temperature $temp" >> "$root/temperature.log"
            kill -CONT "$pid" || true
            kill -TERM "$pid" || true
            wait "$pid" || true
            trap - EXIT
            exit 1
        fi
        if (( temp >= 79 && !paused )); then
            kill -STOP "$pid" || true
            paused=1
        elif (( temp <= 72 && paused )); then
            kill -CONT "$pid" || true
            paused=0
        fi
        sleep 1
    done
    trap - EXIT
    wait "$pid"
}
run_guarded extract
run_guarded evaluate
