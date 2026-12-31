"""Check that B changes training supervision only. Run from repository root."""
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "runs"))
from models.base.models import BaseVideoModel
from train_net_few_shot import _relation_objective, _freeze_backbone, optim
from runs.state_diagnostics import StateDiagnostics
from utils.config import Config


def main():
    torch.manual_seed(18)
    torch.set_num_threads(4)
    with patch("utils.config.ckp.make_checkpoint_dir"):
        cfg = Config(load=True)
    weight = cfg.L3_RELATION.AUX_CE_WEIGHT
    assert weight == 0.05 and cfg.TRAIN.USE_CLASSIFICATION_VALUE == 2.0
    with patch("models.base.adapter.ViT_CLIP.init_weights"):
        model = BaseVideoModel(cfg)
    optimizer = optim.construct_optimizer(model, cfg)
    _freeze_backbone(model, optimizer)
    head = model.model
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 7799109
    model.train()
    _, flow = head.get_feat(torch.randn(8, 3, 224, 224), with_relation=True)
    support = torch.randn(5, 7, 196, 2)
    query = torch.cat([flow, torch.randn(4, 7, 196, 2)])
    cls = torch.tensor([12, 10, 3, 19, 11])
    y = torch.tensor([3, 4, 1, 0, 2])
    labels = torch.tensor([1, 4, 3, 0, 2])
    task = dict(target_labels=y.float(), support_labels=labels.float(),
                batch_class_list=cls, real_target_labels=cls[y],
                support_set=torch.randn(5, 8, 768), target_set=torch.randn(5, 8, 768))
    with patch.object(head, "get_feat", side_effect=[(task["support_set"], support),
                                                     (task["target_set"], query)]):
        out = model(task)
    ref = head.relation_head(support, query, labels)
    torch.testing.assert_close(out["relation_logits"], ref)
    orig = F.cross_entropy(out["logits"], y)
    loss, ce = _relation_objective(orig, out, task, weight)
    torch.testing.assert_close(loss, orig + 0.05 * F.cross_entropy(ref, y))
    assert _relation_objective(orig, {}, task, 0.0)[0] is orig
    # Backprop only the new term. The global head and gate must stay untouched.
    (weight * ce).backward()
    assert head.relation_alpha.grad is None
    assert head.transformer.resblocks[3].Adapter.up.weight.grad is None
    assert head.classification_layer.weight.grad is None
    for p in (head.relation_head.encoder[0].weight, head.transformer.resblocks[2].Adapter.up.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
        print("auxiliary-only gradient", list(p.shape), p.grad.norm().item())
    diag = StateDiagnostics()
    out.update(off_logits=orig.detach().expand(5, 5), shuffled_logits=out["logits"])
    diag.add(0, task, out)
    with TemporaryDirectory() as tmp:
        diag.save(tmp, 1)
        with (Path(tmp) / "predictions.1shot.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        assert [int(r["relation"]) for r in rows] == cls[ref.argmax(-1)].tolist()
    print("PASS original objective at zero, local labels, gradients, relation predictions")


if __name__ == "__main__":
    main()
