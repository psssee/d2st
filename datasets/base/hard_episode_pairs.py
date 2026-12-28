"""Train-only sampler. The parent owns all statistics, workers receive plain IDs."""
import random

import numpy as np
import torch


class HardEpisodePairSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, cfg):
        self.dataset = dataset
        self.classes = sorted(dataset.split_few_shot.get_unique_classes())
        self.way = cfg.TRAIN.WAY
        self.settings = cfg.TRAIN.CLASS_PAIR_CURRICULUM
        self.seed = cfg.RANDOM_SEED
        n = cfg.TRAIN.NUM_CLASS
        if self.classes != list(range(n)) or not 2 <= self.way <= n:
            raise ValueError("Expected contiguous training IDs and at least two ways")
        if cfg.TRAIN.BATCH_SIZE != 1 or cfg.TRAIN.QUERY_PER_CLASS != 1:
            raise ValueError("Pair curriculum expects one episode and one query per class")
        self.edges = (0, self.settings.WARMUP_TASKS, self.settings.LATE_START, len(dataset))
        self.rates = (0., self.settings.MID_RATE, self.settings.LATE_RATE)
        if sorted(self.edges) != list(self.edges) or not all(0 <= r <= 1 for r in self.rates):
            raise ValueError("Invalid curriculum schedule")
        self.seen = np.zeros((n, n), dtype=np.int64)
        self.errors = np.zeros_like(self.seen)
        self.left, self.right = np.triu_indices(n, k=1)
        self.pool = []
        self.observed = self.hard = 0
        self.chosen = set()

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        # Preserve the original random index stream. Select pairs with a
        # separate generator so random tasks keep the original worker RNG.
        rng = random.Random(self.seed)
        hard_steps = set()
        for lo, hi, rate in zip(self.edges, self.edges[1:], self.rates):
            hard_steps.update(rng.sample(range(lo, hi), round((hi - lo) * rate)))
        for step, index in enumerate(torch.utils.data.RandomSampler(self.dataset)):
            pair = None
            if step in hard_steps and self.pool:
                pair = rng.choices(self.pool, cum_weights=self.cumulative, k=1)[0]
            yield index, pair

    def _refresh(self):
        i, j = self.left, self.right
        exposures = self.seen[i, j] + self.seen[j, i]
        errors = self.errors[i, j] + self.errors[j, i]
        rate = errors.sum() / max(1, exposures.sum())
        keep = (exposures >= 2 * self.settings.MIN_PAIR_EPISODES) & (errors > 0)
        self.pool = list(zip(i[keep].tolist(), j[keep].tolist()))
        if self.pool:
            prior = self.settings.PRIOR_EXPOSURES
            smoothed = (errors[keep] + prior * rate) / (exposures[keep] + prior)
            self.cumulative = np.cumsum(smoothed ** 2).tolist()

    def observe(self, classes, true, pred, pair):
        """Map shuffled local query labels and predictions back to real IDs."""
        ids = np.asarray(classes, dtype=np.int64)
        true = np.asarray(true, dtype=np.int64)
        pred = np.asarray(pred, dtype=np.int64)
        if (len(set(ids)) != self.way or sorted(true) != list(range(self.way))
                or len(pred) != self.way or min(pred) < 0 or max(pred) >= self.way
                or min(ids) < 0 or max(ids) >= len(self.classes)):
            raise ValueError("Invalid training episode")
        if pair is not None:
            if not set(pair).issubset(ids):
                raise ValueError("Requested pair missing from training episode")
            self.hard += 1
            self.chosen.add(tuple(pair))
        self.seen[np.ix_(ids, ids)] += 1
        self.seen[ids, ids] -= 1
        wrong = true != pred
        self.errors[ids[true[wrong]], ids[pred[wrong]]] += 1
        self.observed += 1
        if self.observed % self.settings.REFRESH_TASKS == 0:
            self._refresh()

    def snapshot(self):
        return dict(tasks=self.observed, hard=self.hard, unique_pairs=len(self.chosen),
                    eligible=len(self.pool), errors=int(self.errors.sum()),
                    opportunities=int(self.seen.sum()))
