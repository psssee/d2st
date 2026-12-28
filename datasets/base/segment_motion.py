"""Select one original RGB frame per temporal bin, before augmentation."""
import random

import numpy as np
import torch
from torch.utils import dlpack


def candidate_bins(length, segments, per_segment):
    """Disjoint bins cover the entire video. Only very short clips repeat."""
    if min(length, segments, per_segment) < 1:
        raise ValueError("length, segments and candidates must be positive")
    if length < segments:
        return np.rint(np.linspace(0, length - 1, segments)).astype(np.int64)[:, None]
    edges = np.arange(segments + 1) * length // segments
    count = min(per_segment, length // segments)
    widths = np.diff(edges)[:, None]
    if count == 1:
        return edges[:-1, None] + widths // 2
    offsets = np.rint((widths - 1) * np.linspace(0, 1, count)).astype(np.int64)
    return edges[:-1, None] + offsets


def local_change(rgb):
    """Score localized changes across one and two steps on a 32x32 grid."""
    _, h, w, _ = rgb.shape
    rows = np.arange(32) * h // 32
    cols = np.arange(32) * w // 32
    preview = rgb[:, rows[:, None], cols].astype(np.float32)
    gray = (preview @ np.array([0.299, 0.587, 0.114], np.float32)).reshape(len(rgb), -1)
    t = np.arange(len(rgb))
    scores = np.zeros(len(rgb), dtype=np.float32)
    for radius in (1, 2):
        before = gray[np.maximum(t - radius, 0)]
        after = gray[np.minimum(t + radius, len(rgb) - 1)]
        change = np.abs(after - before)
        # Suppress global brightness shifts and isolated noisy pixels.
        change.partition((512, 896, 1008), axis=1)
        scores += change[:, 896:1008].mean(axis=1) - change[:, 512]
    return scores * 0.5


def select_positions(scores, training):
    """Return flat candidate positions, preserving temporal order."""
    segments, count = scores.shape
    if training:
        # Keep a uniform exploration component. Static bins are uniform.
        contrast = scores - scores.min(axis=1, keepdims=True)
        weights = contrast + 0.5 * contrast.mean(axis=1, keepdims=True) + 2.0
        cdf = weights.cumsum(axis=1)
        draws = np.array([random.random() for _ in range(segments)])
        offsets = (cdf < draws[:, None] * cdf[:, -1:]).sum(axis=1)
    else:
        # Stable center preference for ties, with no evaluation RNG.
        order = np.argsort(abs(np.arange(count) - (count - 1) / 2), kind="stable")
        offsets = order[scores[:, order].argmax(axis=1)]
    return np.arange(segments) * count + offsets


def decode_segment_motion(reader, segments, per_segment, training):
    bins = candidate_bins(len(reader), segments, per_segment)
    batch = reader.get_batch(bins.ravel().tolist())
    frames = dlpack.from_dlpack(batch.to_dlpack())
    if bins.shape[1] == 1:
        return frames.clone()
    scores = local_change(frames.numpy()).reshape(bins.shape)
    positions = select_positions(scores, training)
    return frames.index_select(0, torch.as_tensor(positions, dtype=torch.long))
