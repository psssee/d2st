import torch

from models.base.adapter import D2STPatternTokenMatcher, pattern_agreement_gate


def test_pattern_token_matcher_returns_episode_class_logits_and_gradients():
    matcher = D2STPatternTokenMatcher(dim=8, num_patterns=3)
    support = torch.randn(5, 4, 8)
    query = torch.randn(4, 4, 8, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3, 4])

    logits = matcher(support, query, labels)
    (logits.square().mean() + matcher.get_aux_loss()).backward()

    assert logits.shape == (4, 5)
    assert torch.isfinite(logits).all()
    assert matcher.pattern_queries.grad is not None
    assert query.grad is not None
    assert torch.isfinite(matcher.get_aux_loss())
    assert matcher.get_aux_loss().item() >= 0.0


def test_pattern_token_matcher_is_invariant_to_pattern_slot_permutation():
    matcher = D2STPatternTokenMatcher(dim=8, num_patterns=3)
    support = torch.randn(5, 4, 8)
    query = torch.randn(2, 4, 8)
    labels = torch.tensor([0, 1, 2, 3, 4])

    logits = matcher(support, query, labels)
    matcher.pattern_queries.data.copy_(matcher.pattern_queries.data.flip(0))
    permuted_logits = matcher(support, query, labels)

    assert torch.allclose(logits, permuted_logits, atol=1e-6)


def test_pattern_token_matcher_reports_attention_redundancy_diagnostics():
    matcher = D2STPatternTokenMatcher(dim=8, num_patterns=3)
    support = torch.randn(5, 4, 8)
    query = torch.randn(2, 4, 8)
    labels = torch.tensor([0, 1, 2, 3, 4])

    matcher(support, query, labels)
    diagnostics = matcher.get_diagnostics()

    assert diagnostics["pattern_diversity"] >= -1e-5
    assert diagnostics["attention_redundancy"] >= 0.0
    assert diagnostics["diversity_loss"] >= 0.0


def test_pattern_agreement_gate_is_per_query_and_detached():
    base = torch.tensor([[1.0, 0.0, -1.0], [1.0, 0.0, -1.0]])
    pattern = torch.tensor(
        [[2.0, 0.0, -2.0], [-1.0, 0.0, 1.0]], requires_grad=True
    )

    gate = pattern_agreement_gate(base, pattern)

    assert gate.shape == (2,)
    assert torch.all((gate > 0.0) & (gate < 1.0))
    assert gate[0] > gate[1]
    assert not gate.requires_grad
