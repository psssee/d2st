#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PATH=/mnt/data/conda_envs/yanyi2025/D2ST-Adapter/bin:$PATH
cfg=${1:?fresh CPU config required}
python -m py_compile comparisons/*.py
root=$(python - "$cfg" <<'PY'
from pathlib import Path
import hashlib,sys,yaml,shutil
cfg=yaml.safe_load(Path(sys.argv[1]).read_text())
root=Path(cfg['OUTPUT_DIR'])
assert str(root).startswith('/mnt/data/yanyi2025/lrc/code/comparison_results/')
source=Path(cfg['CACHE']['DIR'])
original=yaml.safe_load((source/'config.yaml').read_text())
assert cfg['DEVICE']=='cpu' and not root.exists()
for k in original:
    if k!='OUTPUT_DIR':
        assert cfg[k]==original[k], k
for split in ('val','test'):
    assert hashlib.sha256((source/f'{split}.pt').read_bytes()).hexdigest()==cfg['CACHE'][split]
root.mkdir()
for f in ('val.pt','test.pt'):
    (root/f).symlink_to((source/f).resolve())
shutil.copyfile(source/'extract.log',root/'extract.log')
print(root)
PY
)
cp "$cfg" "$root/config.yaml"
git rev-parse HEAD > "$root/revision.txt"
python -u comparisons/check_sampler.py "$cfg" val test > "$root/sampler.log" 2>&1
python -u comparisons/evaluate.py "$cfg" > "$root/evaluate.log" 2>&1
python -u comparisons/audit.py "$cfg" > "$root/audit.log" 2>&1
