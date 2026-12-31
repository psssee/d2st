"""Matched episodes from SSv2 frame features. No query fitting or checkpoint selection."""
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import random
import sys

import torch
import torch.nn.functional as F
import yaml

# From models/base/adapter.py at 4179eda, also D2ST-Adapter bc99d4f.
def OTAM_dist(dists, lbda=0.5):
    dists = F.pad(dists, (1, 1), 'constant', 0)
    cum_dists = torch.zeros(dists.shape, device=dists.device)

    # top row
    for m in range(1, dists.shape[3]):
        cum_dists[:, :, 0, m] = dists[:, :, 0, m] + cum_dists[:, :, 0, m - 1]

    # remaining rows
    for l in range(1, dists.shape[2]):
        # first non-zero column
        cum_dists[:, :, l, 1] = dists[:, :, l, 1] - lbda * torch.log(torch.exp(- cum_dists[:, :, l - 1, 0] / lbda) + torch.exp(- cum_dists[:, :, l - 1, 1] / lbda) + torch.exp(- cum_dists[:, :, l, 0] / lbda))

        # middle columns
        for m in range(2, dists.shape[3] - 1):
            cum_dists[:, :, l, m] = dists[:, :, l, m] - lbda * torch.log(torch.exp(- cum_dists[:, :, l - 1, m - 1] / lbda) + torch.exp(- cum_dists[:, :, l, m - 1] / lbda))

        # last column
        cum_dists[:, :, l, -1] = dists[:, :, l, -1] - lbda * torch.log(torch.exp(- cum_dists[:, :, l - 1, -2] / lbda) + torch.exp(- cum_dists[:, :, l - 1, -1] / lbda) + torch.exp(- cum_dists[:, :, l, -2] / lbda))
    return cum_dists[:, :, -1, -1]



def episode(cfg, groups, index, shot):
    # Preserve class order, annotation order and separate episode/frame random streams.
    rng = random.Random(cfg['RANDOM_SEED'] + cfg['TEST']['EPISODE_SEED'] + index)
    frames = random.Random(cfg['TEST']['FRAME_SEED'] + index)
    labels = rng.sample(sorted(groups), cfg['TRAIN']['WAY'])
    t = cfg['DATA']['NUM_INPUT_FRAMES']
    ids = []
    for label in labels:
        row = []
        for start, n in rng.sample(groups[label], shot + 1):
            width = n // t
            if width:
                indices = [frames.randrange(j*width, (j+1)*width) for j in range(t)]
            else:
                assert n > 0 and cfg['DATA']['REPEAT_SHORT_CLIPS']
                indices = torch.linspace(0, n-1, t).round().long().tolist()
            row.append([start + k for k in indices])
        ids.append(row)
    return labels, ids


def distances(x, temperature):
    # B, ways, shots+1, frames, features. Last video in each row is the query.
    s, q = x[:,:,:-1].mean(2), x[:,:,-1]
    proto = (q.mean(2)[:,:,None] - s.mean(2)[:,None]).square().sum(-1)
    dist = 1 - F.normalize(q,dim=-1)[:,:,None] @ F.normalize(s,dim=-1)[:,None].transpose(-2,-1)
    bimhm = dist.amin(-1).sum(-1) + dist.amin(-2).sum(-1)
    d = dist.flatten(0,1)
    otam = OTAM_dist(d, temperature) + OTAM_dist(d.transpose(-2,-1), temperature)
    return dict(proto=proto, otam=otam.reshape_as(proto), bimhm=bimhm)


def evaluate(cfg, split, files, predictions):
    root = Path(cfg['OUTPUT_DIR'])
    feature_map = torch.load(root / f'{split}.pt', map_location='cpu')
    groups, offset, vectors = defaultdict(list), 0, []
    annotation = Path(cfg['DATA']['ANNO_DIR']) / f'{split}_few_shot.txt'
    for line in annotation.read_text().splitlines():
        category, name = line.split('//')
        z = feature_map.pop(name)
        groups[int(category[len(split):])].append((offset, len(z)))
        offset += len(z)
        vectors.append(z)
    assert not feature_map
    bank = torch.cat(vectors).to(cfg.get('DEVICE','cuda')).float()
    total = cfg['TRAIN']['NUM_TEST_TASKS']
    batch = cfg['TEST']['EPISODE_BATCH']
    way = cfg['TRAIN']['WAY']
    assert cfg['TRAIN']['QUERY_PER_CLASS_TEST'] == 1
    shots = cfg['TEST']['VAL_SHOT' if split == 'val' else 'SHOT']
    for shot in shots:
        counts = {m: [] for m in files}
        digest = hashlib.sha256()
        for start in range(0, total, batch):
            labels, ids = zip(*(episode(cfg, groups, i, shot) for i in range(start, min(total,start+batch))))
            idx = torch.tensor(ids)
            digest.update(idx.numpy().tobytes())
            target = torch.tensor(labels)
            scores = distances(bank[idx.to(bank.device)], cfg['MODEL']['OTAM_LAMBDA'])
            for name, score in scores.items():
                assert torch.isfinite(score).all()
                pred = target.gather(1, score.argmin(-1).cpu())
                counts[name].extend((pred == target).sum(1).tolist())
                for i, (truth, guess) in enumerate(zip(target.tolist(),pred.tolist()), start):
                    print(split, shot, i, *truth, *guess, sep='\t', file=predictions[name])
        for name, values in counts.items():
            assert len(values) == total
            result = dict(split=split, shot=shot, episodes=total, correct=sum(values), queries=total*way,
                          top1=round(100*sum(values)/(total*way), 4), frame_ids_sha256=digest.hexdigest())
            print(json.dumps(result), file=files[name], flush=True)
            print(name, result)


@torch.no_grad()
def main(cfg):
    assert cfg['TEST']['ENABLE'] and not cfg['TRAIN']['AUTO_RESUME']
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(cfg['RANDOM_SEED'])
    root = Path(cfg['OUTPUT_DIR'])
    with ExitStack() as stack:
        logs, predictions = {}, {}
        for name in cfg['MODEL']['METHODS']:
            out = root / name
            out.mkdir()
            predictions[name] = stack.enter_context((out/'predictions.tsv').open('x'))
            print('split\tshot\tepisode\ttrue0\ttrue1\ttrue2\ttrue3\ttrue4\tpred0\tpred1\tpred2\tpred3\tpred4', file=predictions[name])
        for split in ('val', 'test'):
            for name in predictions:
                logs[name] = stack.enter_context((root/name/f'{split}.log').open('x'))
            evaluate(cfg, split, logs, predictions)
            for f in logs.values():
                print('COMPLETE', file=f)
    print('COMPLETE all comparisons')


if __name__ == '__main__':
    main(yaml.safe_load(Path(sys.argv[1]).read_text()))
