import torch

from models.base.adapter import D2STPatternTokenMatcher


def test_pattern_token_matcher_returns_episode_class_logits_and_gradients():
    matcher = D2STPatternTokenMatcher(dim=8, num_patterns=3)
    support = torch.randn(5, 4, 8)
    query = torch.randn(4, 4, 8, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3, 4])

    logits = matcher(support, query, labels)
    logits.square().mean().backward()

    assert logits.shape == (4, 5)
    assert torch.isfinite(logits).all()
    assert matcher.pattern_queries.grad is not None
    assert query.grad is not None


def test_pattern_token_matcher_is_invariant_to_pattern_slot_permutation():
    matcher = D2STPatternTokenMatcher(dim=8, num_patterns=3)
    support = torch.randn(5, 4, 8)
    query = torch.randn(2, 4, 8)
    labels = torch.tensor([0, 1, 2, 3, 4])

    logits = matcher(support, query, labels)
    matcher.pattern_queries.data.copy_(matcher.pattern_queries.data.flip(0))
    permuted_logits = matcher(support, query, labels)

    assert torch.allclose(logits, permuted_logits, atol=1e-6)
