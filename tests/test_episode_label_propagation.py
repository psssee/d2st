import unittest

import torch

from models.base.episode_label_propagation import D2STEpisodeLabelPropagator


class EpisodeLabelPropagationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.module = D2STEpisodeLabelPropagator(
            temperature=0.2,
            propagation=0.5,
            iterations=5,
            neighbors=3,
        )

    def test_output_shape_and_class_mapping(self):
        support = torch.randn(6, 4, 8)
        query = torch.randn(3, 4, 8)
        labels = torch.tensor([10, 20, 30, 10, 20, 30])
        logits = torch.randn(3, 3)

        refined = self.module(support, query, labels, logits)

        self.assertEqual(refined.shape, logits.shape)
        self.assertTrue(torch.isfinite(refined).all())
        self.assertTrue(torch.allclose(refined.exp().sum(dim=-1), torch.ones(3)))

    def test_gradients_reach_query_features_and_logits(self):
        support = torch.randn(5, 4, 8, requires_grad=True)
        query = torch.randn(5, 4, 8, requires_grad=True)
        labels = torch.arange(5)
        logits = torch.randn(5, 5, requires_grad=True)

        loss = self.module(support, query, labels, logits).square().mean()
        loss.backward()

        self.assertIsNotNone(support.grad)
        self.assertIsNotNone(query.grad)
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(query.grad).all())
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_rejects_logits_with_wrong_way_count(self):
        with self.assertRaisesRegex(ValueError, "one column per support class"):
            self.module(
                torch.randn(5, 4, 8),
                torch.randn(5, 4, 8),
                torch.arange(5),
                torch.randn(5, 4),
            )


if __name__ == "__main__":
    unittest.main()
