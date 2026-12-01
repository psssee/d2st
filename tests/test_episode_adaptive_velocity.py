import torch

from models.base.adapter import D2STMultiVelocityMatcher


def _matcher(adaptive=True):
    return D2STMultiVelocityMatcher(
        dim=8,
        num_frames=4,
        velocities=(1, 2),
        hidden_ratio=0.5,
        dropout=0.0,
        adaptive_weight_enable=adaptive,
        adaptive_hidden_dim=8,
    )


def test_adaptive_velocity_initialization_matches_global_weights():
    matcher = _matcher()
    matcher.velocity_logits.data.copy_(torch.tensor([0.8, -0.3]))
    support = torch.randn(3, 4, 8)
    query = torch.randn(2, 4, 8)

    weights = matcher._get_velocity_weights(support, query)
    global_weights = torch.softmax(matcher.velocity_logits, dim=0)

    assert weights.shape == (2, 2)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2))
    assert torch.allclose(weights, global_weights.expand_as(weights))


def test_adaptive_velocity_matcher_forward_and_gate_gradients():
    matcher = _matcher()
    support = torch.randn(3, 4, 8)
    query = torch.randn(2, 4, 8, requires_grad=True)
    labels = torch.tensor([0, 1, 1])

    logits = matcher(support, query, labels)
    logits.square().mean().backward()

    assert logits.shape == (2, 2)
    assert matcher.velocity_weight_gate[-1].weight.grad is not None
    assert query.grad is not None
    assert torch.isfinite(logits).all()


def test_disabled_adaptive_weights_keep_original_global_behavior():
    matcher = _matcher(adaptive=False)
    matcher.velocity_logits.data.copy_(torch.tensor([-0.2, 0.6]))
    support = torch.randn(2, 4, 8)
    query = torch.randn(3, 4, 8)

    weights = matcher._get_velocity_weights(support, query)

    assert torch.allclose(
        weights,
        torch.softmax(matcher.velocity_logits, dim=0).expand_as(weights),
    )
