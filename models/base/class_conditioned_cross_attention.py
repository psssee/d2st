from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassConditionedCrossAttention(nn.Module):
    """Class-conditioned frame matching residual for D2ST episodes."""

    def __init__(self, dim: int, temperature: float = 0.1, distance_scale: float = 16.0):
        super().__init__()
        self.temperature = max(float(temperature), 1e-4)
        self.distance_scale = float(distance_scale)
        self.query_projection = nn.Linear(dim, dim, bias=False)
        self.key_projection = nn.Linear(dim, dim, bias=False)
        self.value_projection = nn.Linear(dim, dim, bias=False)
        self.output_norm = nn.LayerNorm(dim)

    @staticmethod
    def _class_prototypes(support_features, support_labels):
        labels = torch.unique(support_labels, sorted=True)
        return torch.stack([
            support_features[support_labels == label].mean(dim=0)
            for label in labels
        ])

    def forward(self, support_features, query_features, support_labels):
        prototypes = self._class_prototypes(support_features, support_labels)
        query = self.query_projection(query_features)
        keys = self.key_projection(prototypes)
        values = self.value_projection(prototypes)

        attention_logits = torch.einsum("qtd,csd->qcts", query, keys)
        attention = F.softmax(
            attention_logits / (query.shape[-1] ** 0.5 * self.temperature),
            dim=-1,
        )
        context = torch.einsum("qcts,csd->qctd", attention, values)
        attended_query = self.output_norm(query[:, None] + context)

        query_norm = F.normalize(attended_query, dim=-1, eps=1e-6)
        support_norm = F.normalize(keys, dim=-1, eps=1e-6)
        frame_similarity = torch.einsum(
            "qctd,csd->qcts", query_norm, support_norm
        )
        matched_similarity = frame_similarity.amax(dim=-1).mean(dim=-1)
        return -(1.0 - matched_similarity) * self.distance_scale
