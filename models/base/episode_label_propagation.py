import torch
import torch.nn.functional as F
from torch import nn


class D2STEpisodeLabelPropagator(nn.Module):
    """Refine query scores by propagating labels over an episode feature graph."""

    def __init__(self, temperature=0.2, propagation=0.5, iterations=5, neighbors=5):
        super().__init__()
        self.temperature = max(float(temperature), 1e-6)
        self.propagation = min(max(float(propagation), 0.0), 0.99)
        self.iterations = max(int(iterations), 1)
        self.neighbors = max(int(neighbors), 1)
        self.register_buffer("last_logit_delta", torch.tensor(0.0), persistent=False)

    def forward(self, support_features, query_features, support_labels, logits):
        if support_features.ndim != 3 or query_features.ndim != 3:
            raise ValueError(
                "Episode label propagation expects support/query features as "
                f"(B,T,D), got {tuple(support_features.shape)} and "
                f"{tuple(query_features.shape)}"
            )
        support_labels = support_labels.to(device=support_features.device).long()
        class_ids = torch.unique(support_labels, sorted=True)
        if logits.ndim != 2 or logits.shape != (query_features.shape[0], class_ids.numel()):
            raise ValueError(
                "Episode label propagation expects logits with one column per "
                f"support class, got {tuple(logits.shape)} for "
                f"{class_ids.numel()} classes"
            )

        support_nodes = support_features.mean(dim=1)
        query_nodes = query_features.mean(dim=1)
        nodes = F.normalize(torch.cat([support_nodes, query_nodes], dim=0), dim=-1, eps=1e-6)
        similarity = torch.matmul(nodes, nodes.transpose(0, 1)).clamp_min(0.0)
        node_count = nodes.shape[0]
        similarity.fill_diagonal_(0.0)
        neighbor_count = min(self.neighbors, max(node_count - 1, 1))
        neighbor_indices = similarity.topk(neighbor_count, dim=-1).indices
        sparse_mask = torch.zeros_like(similarity).scatter_(1, neighbor_indices, 1.0)
        affinity = similarity * sparse_mask
        affinity = torch.maximum(affinity, affinity.transpose(0, 1))
        affinity.fill_diagonal_(0.0)
        affinity = torch.exp((affinity - 1.0) / self.temperature) * (affinity > 0).to(affinity.dtype)

        degree = affinity.sum(dim=-1).clamp_min(1e-6)
        transition = affinity / degree.unsqueeze(-1)

        support_targets = F.one_hot(
            (support_labels[:, None] == class_ids[None, :]).long().argmax(dim=-1),
            num_classes=class_ids.numel(),
        ).to(dtype=logits.dtype)
        query_initial = F.softmax(logits, dim=-1)
        labels = torch.cat([support_targets, query_initial], dim=0)
        support_count = support_features.shape[0]
        for _ in range(self.iterations):
            propagated = torch.matmul(transition, labels)
            labels = torch.cat(
                [support_targets, (1.0 - self.propagation) * query_initial + self.propagation * propagated[support_count:]],
                dim=0,
            )

        query_probabilities = labels[support_count:].clamp_min(1e-8)
        query_probabilities = query_probabilities / query_probabilities.sum(dim=-1, keepdim=True)
        refined_logits = query_probabilities.log()
        self.last_logit_delta.copy_(
            (refined_logits - F.log_softmax(logits, dim=-1)).detach().abs().mean().to(
                self.last_logit_delta
            )
        )
        return refined_logits

    def get_diagnostics(self):
        return {"logit_delta": self.last_logit_delta.detach().item()}
