"""CPU preflight for D/B/C. Uses temporary outputs, no pretrained downloads."""
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import torch
from torch.nn import functional as F

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "runs")]
import train_net_few_shot as train
from run import _prepare_data
from models.base.models import BaseVideoModel
from runs.state_diagnostics import StateDiagnostics
from utils.config import Config


def verify_data(cfg):
    splits = {}
    for name in ("train", "val", "test"):
        loader = train.build_loader(cfg, name)
        ds = loader.dataset
        rows = (Path(cfg.DATA.ANNO_DIR) / f"{name}_few_shot.txt").read_text().splitlines()
        ids = [r.split("//")[1] for r in rows]
        assert ids == ds.split_few_shot.videos
        assert [int(r.split("//")[0][len(name):]) for r in rows] == ds.split_few_shot.gt_a_list
        splits[name] = set(ids)
        assert len(ids) == len(splits[name])
        print(name, len(ids), len(set(ds.split_few_shot.gt_a_list)), len(loader))
        if name == "train":
            i = ids.index("96464")
            labels = ds.split_few_shot.gt_a_list
            clip, idx, _ = ds._unpack_seq(ds.get_seq(labels[i], labels[:i].count(labels[i])))
            assert idx == i and clip.shape[0] == 8 and clip.abs().max() > 0
            continue
        sample = ds[0]
        assert torch.equal(sample["support_set"], ds[0]["support_set"])
        assert torch.isfinite(sample["target_set"]).all()
        print("shape", sample["support_set"].shape)
        assert sample["support_set"].shape == (40, 3, 224, 224)
        short = 1653 if name == "val" else ids.index("113474")
        labels = ds.split_few_shot.gt_a_list
        label = labels[short]
        clip, idx, _ = ds._unpack_seq(ds.get_seq(label, labels[:short].count(label)))
        assert idx == short and clip.shape[0] == 8 and clip.abs().max() > 0
        assert not ds._corrupted_videos
    assert sum(map(len, splits.values())) == len(set.union(*splits.values()))


def check_loop(cfg):
    # Trace a miniature update/selection cycle, without writing a checkpoint.
    cfg = cfg.deep_copy()
    cfg.NUM_GPUS = 0
    cfg.TRAIN.NUM_TRAIN_TASKS = 8
    cfg.TRAIN.VAL_FRE_ITER = 4
    cfg.L3_RELATION.GRAD_LOG_PERIOD = 0
    cfg.L3_RELATION.ENABLE = False
    cfg.L3_RELATION.AUX_CE_WEIGHT = 0
    cfg.LOG_PERIOD = 4
    y = torch.arange(5)[None]
    episode = dict(target_labels=y, real_target_labels=y, real_support_labels=y)

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scores = torch.nn.Parameter(torch.zeros(5, 5))

        def forward(self, task):
            return dict(logits=self.scores, class_logits=self.scores.repeat(2, 1))

    class Episodes(list):
        batch_size = 1

    model = Toy()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    events = []
    opt.register_step_post_hook(lambda *a: events.append("step"))
    with patch.object(train, "eval_epoch", side_effect=lambda *a: events.append("val") or 50), \
         patch.object(train.cu, "save_checkpoint", side_effect=lambda *a, **k: events.append("save")):
        train.train_epoch(Episodes([episode] * 8), model, opt, MagicMock(), 0, cfg, MagicMock(), [episode])
    assert events == ["step", "val", "save", "step", "val"], events


def check(cfg, tmp):
    assert cfg.TRAIN.ENABLE and cfg.TEST.ENABLE and not cfg.TRAIN.AUTO_RESUME
    assert cfg.RANDOM_SEED == 18 and cfg.TEST.EPISODE_SEED == 2026
    assert cfg.TRAIN.NUM_TRAIN_TASKS == 30000 and cfg.TRAIN.NUM_TEST_TASKS == 10000
    assert cfg.TRAIN.VAL_FRE_ITER == 10000 and train._selection_split(cfg) == "val"
    assert [c.SUPPORT_SHOT for c, _ in _prepare_data(cfg.deep_copy())] == [1, 1, 5]
    mode = cfg.OUTPUT_DIR.split("_L3_")[1][0]
    assert (cfg.L3_RELATION.ENABLE, cfg.L3_RELATION.TRAIN_ONLY, cfg.L3_RELATION.AUX_CE_WEIGHT) == {
        "C": (True, True, 0.05), "D": (False, False, 0.), "B": (True, False, 0.05)}[mode]
    cfg.OUTPUT_DIR = tmp
    if mode == "C":
        verify_data(cfg)
        check_loop(cfg)
    torch.manual_seed(18)
    with patch("models.base.adapter.ViT_CLIP.init_weights"):
        model = BaseVideoModel(cfg)
    optimizer = train.optim.construct_optimizer(model, cfg)
    train._freeze_backbone(model, optimizer)
    head = model.model
    assert hasattr(head, "relation_alpha") == (mode == "B")
    assert ("relation" in head.get_fusion_weights()) == (mode == "B")
    assert hasattr(head, "relation_head") == (mode != "D")
    cls = torch.tensor([12, 10, 3, 19, 11])
    y = torch.tensor([1, 4, 3, 0, 2])
    model.train()
    if mode != "D":
        # Actual checkpointed transformer on a clip, then a small synthetic episode.
        z, flow = head.get_feat(torch.randn(8, 3, 224, 224), with_relation=True)
        assert flow.shape == (1, 7, 196, 2)
    for shot in (1, 5):
        labels = torch.arange(5).repeat_interleave(shot)[torch.randperm(5 * shot)]
        sup = torch.randn(len(labels), 8, 768)
        query = torch.randn(5, 8, 768)
        sf = torch.randn(len(labels), 7, 196, 2)
        qf = torch.randn(5, 7, 196, 2)
        if shot == 1 and mode != "D":
            query = torch.cat([z.reshape(1, 8, -1), query[1:]])
            qf = torch.cat([flow, qf[1:]])
        task = dict(support_set=sup, target_set=query, support_labels=labels,
                    target_labels=y, batch_class_list=cls, real_target_labels=cls[y],
                    real_support_labels=cls[labels], state_diagnostics=True)

        def features(x, with_relation=False):
            assert with_relation == (mode == "B" or (mode == "C" and model.training))
            return (x, sf if x is sup else qf) if with_relation else x

        with patch.object(head, "get_feat", side_effect=features):
            model.eval()
            with torch.no_grad():
                out = model(task)
                assert ("relation_logits" in out) == (mode == "B")
                diag = StateDiagnostics()
                diag.add(0, task, out)
                diag.save(tmp, shot)
                with open(Path(tmp) / f"predictions.{shot}shot.tsv") as f:
                    rows = list(csv.DictReader(f, delimiter="\t"))
                assert len(rows) == 5 and ("relation" in rows[0]) == (mode == "B")
                if mode == "C":
                    head.relation_enable = False
                    torch.testing.assert_close(model(task)["logits"], out["logits"], rtol=0, atol=0)
                    head.relation_enable = True
            if shot != 1:
                continue
            model.train()
            out = model(task)
            main = F.cross_entropy(out["logits"], y) + 2 * F.cross_entropy(
                out["class_logits"], torch.cat([cls[labels], cls[y]]))
            loss, ce = train._relation_objective(main, out, task, cfg.L3_RELATION.AUX_CE_WEIGHT)
            if mode == "D":
                assert loss is main and ce is None
            else:
                encoder = head.relation_head.encoder[0].weight
                assert (torch.autograd.grad(main, encoder, retain_graph=True, allow_unused=True)[0]
                        is None) == (mode == "C")
                torch.testing.assert_close(loss, main + 0.05 * ce)
                norms = train._relation_gradients(model, main, 0.05 * ce)
                assert min(norms[:2]) > 0 and all(p.grad is None for p in model.parameters())
                # A second backward of the total must equal the sum of the two probe gradients.
                shared = head.transformer.resblocks[2].Adapter.up.weight
                reference = torch.autograd.grad(loss, shared, retain_graph=True)[0]
                print("gradient probe", norms)
            loss.backward()
            if mode != "D":
                torch.testing.assert_close(shared.grad, reference)
                assert torch.isfinite(encoder.grad).all() and encoder.grad.norm() > 0
            if mode == "B":
                assert head.relation_alpha.grad is not None
            optimizer.step()
            optimizer.zero_grad()
    print("PASS", mode, "1/5-shot diagnostics, loss and optimizer")


if __name__ == "__main__":
    torch.set_num_threads(4)
    with TemporaryDirectory() as tmp, patch("utils.config.ckp.make_checkpoint_dir"):
        check(Config(load=True), tmp)
