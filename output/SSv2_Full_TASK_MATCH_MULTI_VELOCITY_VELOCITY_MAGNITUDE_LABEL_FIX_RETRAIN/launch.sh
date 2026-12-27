#!/bin/bash
set -eo pipefail
cd /mnt/data/yanyi2025/lrc/code/D2ST-original-best-three-module
rev=$1
cfg=$2
out=$3
exec >> "$out/queue.log" 2>&1
trap 'echo $? > "$out/exit_code"' EXIT
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate d2st
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
echo "$(date -Is) checking GPU 1, commit $rev"
free_gpu(){
 local pids mem
 pids=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
 mem=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
 [[ -z "$pids" && "$mem" -gt 3000 ]]
}
if ! free_gpu; then
 echo "$(date -Is) waiting for GPU 1 to have no compute processes"
 until free_gpu && sleep 4 && free_gpu; do sleep 30; done
fi
test "$(git rev-parse HEAD)" = "$rev"
git diff --quiet HEAD -- models datasets runs utils config
test ! -e "$out/console.log" && test ! -e "$out/train.log" && test ! -e "$out/test.log" || exit 2
if ps -C python,python3,python3.10 -o args= | grep -F -- "$cfg"; then exit 3; fi
echo "$(date -Is) starting $cfg"
python -u runs/run.py --cfg "$cfg" > "$out/console.log" 2>&1
echo "$(date -Is) run finished"
