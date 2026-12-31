"""Differentiable motion relations from early ViT patch features."""
import torch
from torch import nn
from torch.nn import functional as F


class L3Relation(nn.Module):
    def __init__(self, spec, frames, side):
        super().__init__()
        self.temperature = float(spec.TEMPERATURE)
        self.scale = float(spec.SCORE_SCALE)
        self.frames = frames
        self.side = side
        axis = torch.arange(side, dtype=torch.float32)
        xy = torch.cartesian_prod(axis, axis).flip(-1)
        offset = xy[None, :, :] - xy[:, None, :]
        distance = offset.norm(dim=-1)
        angle = torch.atan2(offset[..., 1], offset[..., 0])
        sector = (angle * (4 / torch.pi)).round().long() % 8
        sector = sector + 8 * (distance > 3).long()
        bins = F.one_hot(sector, 16).float() * ((distance > 0) & (distance <= 6))[..., None]
        bins = bins / bins.sum((0, 1)).clamp_min(1)
        self.register_buffer("xy", xy, persistent=False)
        self.register_buffer("bins", bins.flatten(0, 1), persistent=False)
        self.register_buffer("mask", offset.abs().amax(-1) > spec.RADIUS, persistent=False)
        gen = torch.Generator().manual_seed(int(spec.SHUFFLE_SEED))
        idx = torch.stack([torch.randperm(len(xy), generator=gen) for _ in range(frames-1)])
        self.register_buffer("permutation", idx, persistent=False)
        self.encoder = nn.Sequential(nn.Linear(64, spec.HIDDEN, bias=False),
                                     nn.GELU(), nn.Linear(spec.HIDDEN, 64, bias=False))

    def flow(self, patches):
        x = F.normalize(patches.float(), dim=-1)
        a = (x[:, :-1] @ x[:, 1:].transpose(-1, -2)) / self.temperature
        a = a.masked_fill(self.mask, -torch.inf)
        prob = a.softmax(-1) * a.softmax(-2)
        prob = prob / prob.sum(-1, keepdim=True).clamp_min(1e-12)
        return prob @ self.xy - self.xy

    def encode(self, flow, shuffle=False):
        if shuffle:
            # Fixed permutations shared across clips for a reproducible spatial control.
            index = self.permutation[None, :, :, None].expand_as(flow)
            flow = flow.gather(2, index)
        v = flow.flatten(0, 1)
        speed = (v - v.median(1, keepdim=True).values).norm(dim=-1)
        weight = (speed[:, :, None] - speed[:, None, :]).relu()
        diff = v[:, :, None, :] - v[:, None, :, :]
        moments = torch.cat([diff, diff.abs()], -1) * weight[..., None]
        hist = moments.flatten(1, 2).transpose(1, 2) @ self.bins
        x = F.normalize(hist.transpose(1, 2).reshape(len(flow), self.frames-1, 64),
                        dim=-1, eps=1e-5)
        return F.normalize(x + self.encoder(x), dim=-1, eps=1e-5)

    def forward(self, support, query, labels, shuffle=False):
        feat = self.encode(torch.cat([support, query]), shuffle)
        s, q = feat.split([len(support), len(query)])
        # Order-independent support grouping, including shuffled 5-shot episodes.
        groups = (labels[:, None] == labels.unique(sorted=True)[None, :]).to(feat.dtype)
        groups = groups / groups.sum(0, keepdim=True)
        scores = q.flatten(1) @ s.flatten(1).t() / (self.frames-1)
        return (scores @ groups) * self.scale
