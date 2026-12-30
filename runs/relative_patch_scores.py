"""Fixed descriptors. Coordinates are measured in ViT patches."""
import torch
import torch.nn.functional as F


def relations(flow, coords):
    # Keep offset direction and distance to each reference, including sign.
    offset = coords[None, :, :] - coords[:, None, :]
    radius = offset.norm(dim=-1)
    orientation = torch.atan2(offset[..., 1], offset[..., 0])
    sector = torch.round(orientation * (4 / torch.pi)).long() % 8
    sector = sector + 8 * (radius > 3).long()
    bins = F.one_hot(sector, 16).float() * ((radius > 0) & (radius <= 6))[..., None]
    delta = flow[:, :, None, :] - flow[:, None, :, :]
    # Faster vs slower regions. Weight by speed relative to common motion.
    speed = (flow - flow.median(dim=1, keepdim=True).values).norm(dim=-1)
    weights = (speed[:, :, None] - speed[:, None, :]).relu()
    moments = torch.cat((delta, delta.abs()), -1) * weights[..., None]
    counts = bins.sum((0, 1)).clamp_min(1)
    hist = torch.einsum("nijd,ijk->nkd", moments, bins) / counts[:, None]
    return F.normalize(hist.flatten(1), dim=-1)


def descriptors(patches, ids, spec):
    batch, frames, n, width = patches.shape
    assert (frames, n) == (8, 196)
    xy = torch.arange(14, device=patches.device, dtype=torch.float32)
    coords = torch.cartesian_prod(xy, xy).flip(-1)
    x = F.normalize(patches.float(), dim=-1)
    # Local appearance. Compare pooled 2x2 patch descriptors across videos.
    local = x.reshape(batch, frames, 7, 2, 7, 2, width).mean((3, 5))
    local = F.normalize(local.flatten(2, 3), dim=-1)
    score = x[:, :-1] @ x[:, 1:].transpose(-1, -2)
    mask = (coords[:, None] - coords[None]).abs().amax(-1) > spec.RADIUS
    score = (score / spec.TEMPERATURE).masked_fill(mask, -torch.inf)
    # Mutual soft correspondence suppresses many-to-one matches.
    prob = score.softmax(-1) * score.softmax(-2)
    prob = prob / prob.sum(-1, keepdim=True).clamp_min(1e-12)
    flow = (prob @ coords - coords).reshape(-1, n, 2)
    perms = []
    for idx in ids.tolist():
        g = torch.Generator().manual_seed(spec.SHUFFLE_SEED + idx)
        perms.extend(torch.randperm(n, generator=g) for _ in range(frames - 1))
    order = torch.stack(perms).to(flow.device)
    shuffled = flow.gather(1, order[..., None].expand_as(flow))
    real = relations(flow, coords).view(batch, frames - 1, -1)
    null = relations(shuffled, coords).view_as(real)
    return local, real, null


def auxiliary(local, motion, null, s, q):
    # Match each shot separately, average scores. Keep local appearance
    # independent of the estimated flow. No labels from the query enter here.
    support = local[s].flatten(1, 2)
    query = local[q]
    appearance = 0
    for t in range(local.shape[1]):
        v = query[:, :, None, t] @ support[:, None, :, t].transpose(-1, -2)
        appearance = appearance + (v.amax(-1).mean(-1) + v.amax(-2).mean(-1)) * 0.5
    b = appearance.reshape(len(q), q.size(1), s.size(1), s.size(2)).mean(-1) / local.shape[1]

    def match(x):
        return torch.einsum("bqtd,bcktd->bqck", x[q], x[s]).mean(-1) / x.size(1)

    return b, match(motion), match(null)


def fuse(dual, scores, alpha):
    # Give B, C and D the same per-query score spread without tuning on labels.
    scale = dual.std(-1, keepdim=True, unbiased=False)
    result = [dual]
    for score in scores:
        centered = score - score.mean(-1, keepdim=True)
        norm = score.std(-1, keepdim=True, unbiased=False).clamp_min(1e-5)
        result.append(dual + alpha * scale * centered / norm)
    return torch.stack(result, -1)
