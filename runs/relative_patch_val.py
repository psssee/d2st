"""Independent frozen validation entry. Never dispatch the training loop."""
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path.cwd()))
from datasets.base.builder import build_dataset
from models.base.adapter import OTAM_dist
from models.base.models import BaseVideoModel
from utils.checkpoint import normal_to_sub_bn
from utils.config import Config
from relative_patch_scores import auxiliary, descriptors, fuse, relations


def fixed_interval(original, length, fps, index, views, count, interval):
    if 0 < length < count:
        return torch.linspace(0, length - 1, count).round().long().tolist()
    return original(length, fps, index, views, count, interval)


class ValidationClips(Dataset):
    def __init__(self, data, seed):
        self.data = data
        self.seed = seed
        counts = Counter()
        self.positions = []
        for label in data.split_few_shot.gt_a_list:
            self.positions.append((label, counts[label]))
            counts[label] += 1

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        label, pos = self.positions[i]
        random.seed(self.seed + i)
        torch.manual_seed(self.seed + i)
        original = self.data._interval_based_sampling
        short = []

        def sample(vid_length, vid_fps, clip_idx, num_clips, num_frames, interval):
            if vid_length < num_frames:
                short.append(vid_length)
            return fixed_interval(original, vid_length, vid_fps, clip_idx, num_clips, num_frames, interval)

        with patch.object(self.data, "_interval_based_sampling", sample):
            clip, idx, _ = self.data._unpack_seq(self.data.get_seq(label, pos))
        if idx != i or not clip.abs().max() or not torch.isfinite(clip).all():
            raise RuntimeError(f"Bad clip at validation index {i}")
        return i, clip, short[0] if short else 0


def validation_data(cfg, path, spec):
    data = Path(cfg.DATA.ANNO_DIR)
    rows = (data / "val_few_shot.txt").read_text().splitlines()
    ids = [r.split("//")[-1] for r in rows]
    assert len(rows) == len(set(ids)) == 1926 and all(r.startswith("val") for r in rows)
    for split in ("train", "test"):
        other = (data / (split + "_few_shot.txt")).read_text().splitlines()
        assert not set(ids).intersection(r.split("//")[-1] for r in other)
    # The legacy reader hardcodes a test filename and prefix. Only this
    # run's private directory is redirected. Verify every ID and label.
    (path / "test_few_shot.txt").write_text("".join("test" + r[3:] + "\n" for r in rows))
    cfg.DATA.ANNO_DIR = str(path)
    dataset = build_dataset(cfg, "test")
    split = dataset.split_few_shot
    assert ids == list(split.videos)
    labels = [int(r.split("//")[0][3:]) for r in rows]
    assert labels == list(split.gt_a_list) and len(set(labels)) == 12
    return ValidationClips(dataset, spec.FRAME_SEED), labels


def extract(head, clips, labels, out, spec):
    captured = []
    hook = head.ln_post.register_forward_hook(lambda _, inp, y: captured.append(y[:, 1:]))
    features = [[], [], [], []]
    short = {}
    loader = DataLoader(clips, batch_size=spec.CLIP_BATCH, num_workers=2, shuffle=False)
    for i, (ids, clips_batch, lengths) in enumerate(loader):
        assert ids[0].item() == i * spec.CLIP_BATCH
        short.update({int(k): int(v) for k, v in zip(ids, lengths) if v})
        cls = head.get_feat(clips_batch.flatten(0, 1).cuda()).reshape(len(ids), 8, -1)
        assert len(captured) == 1
        tokens = captured.pop().reshape(len(ids), 8, 196, -1)
        local, motion, null = descriptors(tokens, ids, spec)
        for bank, vec in zip(features, (cls, local.half(), motion, null)):
            assert torch.isfinite(vec).all()
            bank.append(vec.cpu())
        if i % 25 == 0 or i == len(loader) - 1:
            print(time.ctime(), "encoded", int(ids[-1]) + 1, "of", len(labels), "short", short)
    hook.remove()
    banks = [torch.cat(x) for x in features]
    assert all(len(x) == len(labels) for x in banks)
    torch.save(dict(banks=banks, labels=labels, short=short), out / "validation.pt")
    return [x.cuda() for x in banks]



def bimhm(similarity):
    distance = 1.0 - similarity
    return -(distance.amin(dim=-1).sum(-1) + distance.amin(dim=-2).sum(-1))


def score(model, support, query):
    batch, ways, shot, frames, width = support.shape
    prototypes = support.mean(dim=2)
    normal_query = F.normalize(query, dim=-1)
    normal_proto = F.normalize(prototypes, dim=-1)
    similarities = torch.einsum("bqtd,bcsd->bqcts", normal_query, normal_proto)
    base = bimhm(similarities)
    task_matcher = model.task_matcher
    context = task_matcher.context_norm(
        query.mean(dim=2) + prototypes.mean(dim=(1, 2)).unsqueeze(1)
    )
    weights = (task_matcher.generator(context) / task_matcher.temperature).softmax(dim=-1)
    task = -(1.0 - (similarities * weights.reshape(batch, -1, 1, frames, frames)).sum(dim=(-1, -2)))
    task = task * task_matcher.distance_scale
    mv_matcher = model.multi_velocity_matcher
    velocity_distances = []
    for speed in mv_matcher.velocities:
        query_motion = mv_matcher._motion_features(query.flatten(0, 1), speed)
        support_motion = mv_matcher._motion_features(prototypes.flatten(0, 1), speed)
        pair_distance = 1.0 - torch.einsum(
            "bqtd,bcsd->bqcts",
            F.normalize(query_motion, dim=-1).reshape(batch, -1, frames - speed, width),
            F.normalize(support_motion, dim=-1).reshape(batch, ways, frames - speed, width),
        )
        pairs = pair_distance.flatten(0, 1)
        forward = OTAM_dist(pairs, lbda=mv_matcher.otam_lambda)
        reverse = OTAM_dist(pairs.transpose(-1, -2), lbda=mv_matcher.otam_lambda)
        velocity_distances.append((forward + reverse).reshape(batch, -1, ways) * (0.5 / (frames - speed)))
    velocity_weights = mv_matcher.velocity_logits.softmax(dim=0)
    velocity = -sum(w * x for w, x in zip(velocity_weights, velocity_distances)) * mv_matcher.distance_scale

    task_gate = model.task_match_alpha.sigmoid()
    velocity_gate = model.multi_velocity_alpha.sigmoid()

    def fuse(base_logits):
        return base_logits + task_gate * (task - base_logits) + velocity_gate * (velocity - base_logits)

    dual = fuse(base)
    return dual


def episodes(positions, shot, seed, n):
    for i in range(n):
        rng = random.Random(seed + i)
        classes = rng.sample(sorted(positions), 5)
        chosen = [rng.sample(positions[c], shot + 1) for c in classes]
        yield [v[:-1] for v in chosen], [v[-1] for v in chosen], classes


def evaluate(head, banks, labels, cfg, out):
    cls, local, motion, null = banks
    spec = cfg.PATCH_VAL
    positions = defaultdict(list)
    for i, label in enumerate(labels):
        positions[label].append(i)
    summary = []
    for shot in cfg.TEST.SHOT:
        for offset in spec.OFFSETS:
            tasks = episodes(positions, shot, cfg.RANDOM_SEED + offset, spec.EPISODES)
            s, q, classes = map(torch.tensor, zip(*tasks))
            scores = []
            for si, qi in zip(s.split(spec.TASK_BATCH), q.split(spec.TASK_BATCH)):
                si, qi = si.cuda(), qi.cuda()
                sup, query = cls[si], cls[qi]
                base = score(head, sup, query)
                if not scores:
                    with patch.object(head, "get_feat", side_effect=lambda x: x):
                        ref = head(dict(support_set=sup[0].flatten(0, 1), target_set=query[0],
                                        support_labels=torch.arange(5, device="cuda").repeat_interleave(shot)))
                    torch.testing.assert_close(base[0], ref["logits"], atol=1e-4, rtol=1e-5)
                aux = auxiliary(local, motion, null, si, qi)
                scores.append(fuse(base, aux, spec.WEIGHT).cpu())
            logits = torch.cat(scores)
            assert torch.isfinite(logits).all()
            pred = logits.argmax(2)
            ok = pred == torch.arange(5)[None, :, None]
            components = "ABCD"
            rec = dict(shot=shot, offset=offset, queries=len(ok)*5)
            for j, name in enumerate(components):
                rec[name] = int(ok[:, :, j].sum())
                rec[name + "_fix"] = int((~ok[:, :, 0] & ok[:, :, j]).sum())
                rec[name + "_break"] = int((ok[:, :, 0] & ~ok[:, :, j]).sum())
            summary.append(rec)
            print("RESULT", json.dumps(rec))
            name = f"{shot}shot.{offset}"
            guesses = classes.gather(1, pred.flatten(1)).reshape_as(pred)
            with (out / (name + ".tsv")).open("x") as f:
                writer = csv.writer(f, delimiter="\t", lineterminator="\n")
                writer.writerow(["episode", "query_idx", "true", *components, "classes"])
                for i, (ids, truth, predictions) in enumerate(zip(q.tolist(), classes.tolist(), guesses.tolist())):
                    for idx, actual, guessed in zip(ids, truth, predictions):
                        writer.writerow([i, idx, actual, *guessed, ",".join(map(str, truth))])
            (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    assert len(summary) == 6
    print("DONE frozen validation", len(summary))


@torch.inference_mode()
def main():
    with patch("utils.config.ckp.make_checkpoint_dir"):
        cfg = Config(load=True)
    spec = cfg.PATCH_VAL
    assert cfg.TRAIN.ENABLE and cfg.TEST.ENABLE and not cfg.TRAIN.AUTO_RESUME
    assert list(cfg.TEST.SHOT) == [1, 5] and cfg.TRAIN.WAY == 5
    assert cfg.RANDOM_SEED == 18 and cfg.DATA.NUM_INPUT_FRAMES == 8
    assert spec.OFFSETS[0] == cfg.TEST.EPISODE_SEED and spec.EPISODES == 2000
    torch.manual_seed(cfg.RANDOM_SEED)
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path(cfg.OUTPUT_DIR)
    with patch("models.base.adapter.ViT_CLIP.init_weights"):
        model = BaseVideoModel(cfg).eval().requires_grad_(False)
    ck = torch.load(spec.CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(normal_to_sub_bn(ck["model_state"], model.state_dict()), strict=True)
    head = model.model
    assert head.task_match_enable and head.multi_velocity_enable and not head.class_conditioned_cross_attention_enable
    print("strict dual checkpoint", ck["epoch"], head.get_fusion_weights())
    del ck
    if "--preflight" in sys.argv:
        raise RuntimeError("use PATCH_PREFLIGHT=1 instead")
    import os
    if os.getenv("PATCH_PREFLIGHT") == "1":
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            clips, labels = validation_data(cfg, Path(tmp), spec)
            for idx in (0, 1600, 1925):
                print("sample", idx, clips[idx][1].shape)
            print("val", len(labels), Counter(labels))
        random_patch = torch.randn(2, 8, 196, 32)
        vec = descriptors(random_patch, torch.arange(2), spec)
        assert not torch.allclose(vec[1], vec[2])
        xy = torch.cartesian_prod(torch.arange(14.), torch.arange(14.))
        assert relations(torch.ones(1, 196, 2), xy).abs().max() == 0
        print("preflight passed")
        return
    out.mkdir(parents=True, exist_ok=False)
    clips, labels = validation_data(cfg, out, spec)
    print("val", len(labels), Counter(labels))
    head.cuda()
    banks = extract(head, clips, labels, out, spec)
    evaluate(head, banks, labels, cfg, out)


if __name__ == "__main__":
    main()
