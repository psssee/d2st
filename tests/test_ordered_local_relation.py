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


def test_ordered_local_relation_logit_calibration_matches_reference_scale():
    torch.manual_seed(19)
    branch_logits = torch.randn(4, 5) * 12.0 - 3.0
    reference_logits = torch.randn(4, 5) * 2.0 + 7.0

    calibrated = D2STOrderedLocalRelationMatcher.calibrate_logits(
        branch_logits, reference_logits
    )
    calibrated_centered = calibrated - calibrated.mean(dim=-1, keepdim=True)
    reference_centered = reference_logits - reference_logits.mean(
        dim=-1, keepdim=True
    )

    torch.testing.assert_close(
        calibrated.mean(dim=-1), reference_logits.mean(dim=-1)
    )
    torch.testing.assert_close(
        calibrated_centered.square().mean(dim=-1).sqrt(),
        reference_centered.square().mean(dim=-1).sqrt(),
    )


def test_ordered_local_relation_calibration_is_finite_for_constant_logits():
    branch_logits = torch.ones(2, 5)
    reference_logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]]).repeat(2, 1)

    calibrated = D2STOrderedLocalRelationMatcher.calibrate_logits(
        branch_logits, reference_logits
    )

    assert torch.isfinite(calibrated).all()
