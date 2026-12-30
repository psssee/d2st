"""Check gradient flow, trainability, multi-shot grouping and control outputs."""
import sys
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory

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
    torch.set_num_threads(4)
    torch.manual_seed(18)
    with patch("utils.config.ckp.make_checkpoint_dir"):
        cfg = Config(load=True)
    assert cfg.TRAIN.ENABLE and cfg.TEST.ENABLE and not cfg.TRAIN.AUTO_RESUME
    assert cfg.TEST.STATE_DIAGNOSTICS and cfg.TEST.EPISODE_SEED == 2026
    assert cfg.TRAIN.NUM_TRAIN_TASKS == 30000 and cfg.TRAIN.NUM_TEST_TASKS == 10000
    assert cfg.TRAIN.VAL_FRE_ITER == 10000 and cfg.RANDOM_SEED == 18
    assert [a[0].SUPPORT_SHOT for a in _prepare_data(cfg)] == [1, 1, 5]
    with patch("models.base.adapter.ViT_CLIP.init_weights"):
        model = BaseVideoModel(cfg)
    opt = optim.construct_optimizer(model, cfg)
    _freeze_backbone(model, opt)
    head = model.model
    assert not head.conv1.weight.requires_grad
    branch = head.relation_head
    assert head.relation_layer == 3
    # A relation-only loss isolates its gradient from the global CLS path.
    model.train()
    _, flow = head.get_feat(torch.randn(8, 3, 224, 224), with_relation=True)
    assert flow.shape == (1, 7, 196, 2)
    v = branch.encode(flow)
    (v * torch.randn_like(v)).mean().backward()
    grad = head.transformer.resblocks[2].Adapter.up.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0
    assert head.transformer.resblocks[3].Adapter.up.weight.grad is None
    print("isolated block 3 adapter gradient", grad.norm().item())
    opt.zero_grad()
    for shot in (1, 5):
        labels = torch.arange(5).repeat_interleave(shot)
        perm = torch.randperm(5 * shot)
        s = torch.randn(5 * shot, 7, 196, 2)
        q = torch.randn(5, 7, 196, 2)
        with torch.no_grad():
            ref = branch(s, q, labels)
            torch.testing.assert_close(ref, branch(s[perm], q, labels[perm]))
        cls = torch.randn(len(s), 8, 768)
        target = torch.randn(5, 8, 768)
        classes = torch.tensor([12, 10, 3, 19, 11])
        y = torch.tensor([1, 4, 3, 0, 2])
        task = dict(support_set=cls[perm], target_set=target, support_labels=labels[perm],
                    target_labels=y, batch_class_list=classes, real_target_labels=classes[y],
                    state_diagnostics=True)
        def features(x, with_relation=False):
            if not with_relation:
                return x
            return x, s[perm] if x is task["support_set"] else q
        with patch.object(head, "get_feat", side_effect=features):
            model.eval()
            with torch.no_grad():
                out = model(task)
                head.relation_enable = False
                torch.testing.assert_close(model(task)["logits"], out["off_logits"])
                head.relation_enable = True
                assert not torch.equal(out["shuffled_logits"], out["logits"])
                d = StateDiagnostics()
                d.add(0, task, out)
                with TemporaryDirectory() as tmp:
                    d.save(tmp, shot)
                    assert len((Path(tmp) / f"predictions.{shot}shot.tsv").read_text().splitlines()) == 6
            model.train()
            before = head.relation_alpha.item()
            enc = branch.encoder[0].weight.detach().clone()
            F.cross_entropy(model(task)["logits"], y).backward()
            opt.step()
            assert head.relation_alpha.item() != before
            assert not torch.equal(enc, branch.encoder[0].weight)
            opt.zero_grad()
            print("PASS", shot, head.get_fusion_weights())
    print("trainable", sum(x.numel() for x in model.parameters() if x.requires_grad))


if __name__ == "__main__":
    check()
