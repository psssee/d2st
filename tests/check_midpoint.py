"""Run with python tests/check_midpoint.py --cfg <full config> from repo root."""
import csv
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "runs"))
from run import _prepare_data
from train_net_few_shot import _freeze_backbone, optim
from models.base.models import BaseVideoModel
from runs.state_diagnostics import StateDiagnostics
from utils.config import Config


def check():
    torch.manual_seed(18)
    torch.set_num_threads(2)
    with patch("utils.config.ckp.make_checkpoint_dir"):
        cfg = Config(load=True)
    assert cfg.TRAIN.ENABLE and cfg.TEST.ENABLE and not cfg.TRAIN.AUTO_RESUME
    assert cfg.TEST.STATE_DIAGNOSTICS and cfg.TEST.EPISODE_SEED == 2026
    assert [task[0].SUPPORT_SHOT for task in _prepare_data(cfg)] == [1, 1, 5]
    assert cfg.DATA.NUM_INPUT_FRAMES == 8 and cfg.MIDPOINT_STATE.WINDOW_FRAMES == 2
    with patch("models.base.adapter.ViT_CLIP.init_weights"):
        model = BaseVideoModel(cfg)
    optimizer = optim.construct_optimizer(model, cfg)
    _freeze_backbone(model, optimizer)
    head = model.model
    assert not head.conv1.weight.requires_grad
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 7790917
    gate = head.midpoint_alpha
    assert gate.item() == -4 and gate.requires_grad
    for shot in (1, 5):
        model.eval()
        s = torch.randn(5, shot, 8, 768)
        q = torch.randn(5, 8, 768)
        perm = torch.randperm(5 * shot)
        classes = torch.tensor([12, 10, 3, 19, 11])
        labels = torch.tensor([1, 4, 3, 0, 2])
        task = dict(support_set=s.flatten(0, 1)[perm], target_set=q,
                    support_labels=torch.arange(5).repeat_interleave(shot)[perm],
                    target_labels=labels, batch_class_list=classes,
                    real_target_labels=classes[labels], state_diagnostics=True)
        with patch.object(head, "get_feat", side_effect=lambda v: v), torch.no_grad():
            out = model(task)
            head.midpoint_enable = False
            torch.testing.assert_close(out["off_logits"], model(task)["logits"])
            head.midpoint_enable = True
            p = s.mean(1)
            sim = torch.einsum("qtd,csd->qcts", F.normalize(q, dim=-1), F.normalize(p, dim=-1))
            dist = 1 - sim
            base = -dist.amin(-1).sum(-1) - dist.amin(-2).sum(-1)
            for k, sl in [("logits", slice(3, 5)), ("tail_logits", slice(6, 8))]:
                expected = 16 * F.cosine_similarity(q[:, None, sl].mean(2), p[None, :, sl].mean(2), dim=-1)
                torch.testing.assert_close(out[k], out["off_logits"] + gate.sigmoid() * (expected - base))
        diag = StateDiagnostics()
        controlled = dict(out, logits=torch.eye(5)[torch.tensor([0, 4, 3, 0, 2])])
        diag.add(0, task, controlled)
        diag.add(2000, task, controlled)
        with tempfile.TemporaryDirectory() as tmp:
            diag.save(tmp, shot)
            for suffix, n in (("first2000", 1), ("all", 2)):
                with (Path(tmp) / f"confusion.{shot}shot.{suffix}.tsv").open() as f:
                    rows = list(csv.reader(f, delimiter="\t"))[1:]
                assert len(rows) == 20
                assert [r[2:4] for r in rows if r[:2] == ["10", "12"]] == [[str(n), str(n)]]
        model.train()
        with patch.object(head, "get_feat", side_effect=lambda v: v):
            result = model(task)
            assert "tail_logits" not in result
            F.cross_entropy(result["logits"], labels).backward()
        assert torch.isfinite(gate.grad) and gate.grad.abs() > 0
        before = gate.item()
        grad = gate.grad.item()
        optimizer.step()
        optimizer.zero_grad()
        assert before != gate.item()
        assert head.get_fusion_weights()["midpoint"] == gate.sigmoid().item()
        print("PASS", shot, "shot", before, grad, gate.item())


if __name__ == "__main__":
    check()
