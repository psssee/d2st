"""Check logs against all individual decisions and verify matched episode identities."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
import yaml


def audit(cfg):
    out = Path(cfg['OUTPUT_DIR'])
    assert yaml.safe_load((out/'config.yaml').read_text()) == cfg
    extract = (out/'extract.log').read_text()
    evaluation = (out/'evaluate.log').read_text()
    assert evaluation.count('COMPLETE all comparisons') == 1
    for text in (extract, evaluation):
        for token in ('Traceback', 'NaN', 'RuntimeError', 'KeyboardInterrupt'):
            assert token not in text
    total = cfg['TRAIN']['NUM_TEST_TASKS']
    groups, prior = {}, set()
    for split in ('train', 'val', 'test'):
        f = Path(cfg['DATA']['ANNO_DIR']) / f'{split}_few_shot.txt'
        rows = [line.split('//') for line in f.read_text().splitlines()]
        names = {name for cls,name in rows}
        assert len(rows) == len(names) and not names.intersection(prior)
        prior.update(names)
        groups[split] = sorted({int(cls[len(split):]) for cls,name in rows})
        if split != 'train':
            assert extract.count(f'COMPLETE {split} {len(names)} ') == 1
            assert hashlib.sha256(f.read_bytes()).hexdigest() in extract
    common = {}
    table = []
    for method in cfg['MODEL']['METHODS']:
        folder = out/method
        preds = folder/'predictions.tsv'
        with preds.open() as fp:
            reader = csv.reader(fp, delimiter='\t')
            assert len(next(reader)) == 13
            for split,shots in [('val',cfg['TEST']['VAL_SHOT']), ('test',cfg['TEST']['SHOT'])]:
                rows = (folder/f'{split}.log').read_text().splitlines()
                assert len(rows) == len(shots)+1 and rows[-1] == 'COMPLETE'
                for shot,line in zip(shots,rows):
                    log = json.loads(line)
                    assert (log['shot'],log['split'],log['episodes'],log['queries']) == (shot,split,total,5*total)
                    assert common.setdefault((split,shot),log['frame_ids_sha256']) == log['frame_ids_sha256']
                    correct = 0
                    for i in range(total):
                        row = next(reader)
                        assert row[:3] == [split,str(shot),str(i)] and len(row) == 13
                        truth,guess = list(map(int,row[3:8])),list(map(int,row[8:]))
                        seed = cfg['RANDOM_SEED'] + cfg['TEST']['EPISODE_SEED'] + i
                        assert truth == random.Random(seed).sample(groups[split],5)
                        assert set(guess).issubset(truth)
                        correct += sum(a == b for a,b in zip(truth,guess))
                    assert correct == log['correct'] and round(correct*100/(total*5),4) == log['top1']
                    table.append([method,split,shot,correct,5*total,log['top1']])
            assert next(reader,None) is None
        print(method,hashlib.sha256(preds.read_bytes()).hexdigest())
    print('method split shot correct queries top1_pct')
    for row in table:
        print(*row)
    print('PASS')

if __name__ == '__main__':
    audit(yaml.safe_load(Path(sys.argv[1]).read_text()))
