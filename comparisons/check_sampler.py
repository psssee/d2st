"""Compare sampled frames with the archived loader, including short clips."""
import ast
from collections import defaultdict
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import torch
import yaml
from evaluate import episode

ref = '6bd18b17dfac5ead51b245129af272fdb3fdc593'
path = 'datasets/base/base_dataset.py'
source = subprocess.check_output(['git','show',ref+':'+path]).decode('utf-8-sig')
fn = next(x for x in ast.walk(ast.parse(source)) if isinstance(x,ast.FunctionDef)
          and x.name == '_interval_based_sampling')
env = dict(random=random, torch=torch)
exec(compile(ast.Module(body=[fn],type_ignores=[]),path,'exec'),env)
sample = env[fn.name]
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())

for split in sys.argv[2:]:
    features = torch.load(Path(cfg['OUTPUT_DIR']) / f'{split}.pt', map_location='cpu')
    groups = defaultdict(list)
    offset = 0
    for row in Path(f'config/ssv2_full/{split}_few_shot.txt').read_text().splitlines():
        label,vid = row.split('//')
        n = len(features[vid])
        groups[int(label[len(split):])].append((offset,n))
        offset += n
    obj = SimpleNamespace(split=split,cfg=SimpleNamespace(
        DATA=SimpleNamespace(REPEAT_SHORT_CLIPS=True,SAMPLING_RATE=50)))
    for shot in ([1] if split == 'val' else [1,5]):
        for i in range(200):
            rng = random.Random(2044+i)
            obj._frame_rng = random.Random(20261211+i)
            classes = rng.sample(sorted(groups),5)
            expected = []
            for k in classes:
                seg = []
                for j in rng.sample(range(len(groups[k])),shot+1):
                    base,n = groups[k][j]
                    seg.append([base+t for t in sample(obj,n,12,0,1,8,50)])
                expected.append(seg)
            assert (classes,expected) == episode(cfg,groups,i,shot)
        print(split, shot, 'PASS 200 episode frame/label checks vs', ref)
    print(split, 'frames',offset,'short clips',sum(len(x)<8 for x in features.values()))
