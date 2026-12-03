import torch

from models.base.adapter import D2STOrderedLocalRelationMatcher


def test_ordered_local_relation_matcher_shape_and_gradients():
    torch.manual_seed(7)
    matcher = D2STOrderedLocalRelationMatcher(
        dim=16,
        num_frames=8,
        hidden_ratio=0.5,
        dropout=0.0,
    )
    support = torch.randn(5, 8, 16, requires_grad=True)
    query = torch.randn(5, 8, 16, requires_grad=True)
    labels = torch.arange(5)

    logits = matcher(support, query, labels)
    assert logits.shape == (5, 5)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert matcher.relation_projection[-1].weight.grad is not None
    assert torch.isfinite(matcher.relation_projection[-1].weight.grad).all()


def test_ordered_local_relations_retain_transition_direction():
    torch.manual_seed(11)
    matcher = D2STOrderedLocalRelationMatcher(
        dim=16,
        num_frames=8,
        hidden_ratio=0.5,
        dropout=0.0,
    )
    features = torch.randn(2, 8, 16)
    forward = matcher._local_relations(features)
    reversed_order = matcher._local_relations(features.flip(dims=(1,))).flip(dims=(1,))

    assert not torch.allclose(forward, reversed_order)
