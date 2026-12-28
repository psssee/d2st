import random
import unittest
from types import SimpleNamespace as NS

import torch

from datasets.base.hard_episode_pairs import HardEpisodePairSampler


class Episodes:
    split_few_shot = NS(get_unique_classes=lambda: list(range(8)))

    def __len__(self):
        return 30000

    def __getitem__(self, request):
        return request[1] or (-1, -1)


def sampler():
    settings = NS(WARMUP_TASKS=5000, LATE_START=15000, MID_RATE=.2, LATE_RATE=.3,
                  MIN_PAIR_EPISODES=10, REFRESH_TASKS=200, PRIOR_EXPOSURES=20)
    train = NS(CLASS_PAIR_CURRICULUM=settings, WAY=5, NUM_CLASS=8,
               BATCH_SIZE=1, QUERY_PER_CLASS=1)
    return HardEpisodePairSampler(Episodes(), NS(TRAIN=train, RANDOM_SEED=18))


def fill(s):
    for _ in range(200):
        s.observe([7, 2, 1, 5, 4], [4, 1, 3, 0, 2], [4, 0, 3, 1, 2], None)


class CurriculumTest(unittest.TestCase):
    def test_mapping_and_opportunities(self):
        s = sampler()
        fill(s)
        self.assertEqual(s.errors[7, 2], 200)
        self.assertEqual(s.errors[2, 7], 200)
        self.assertEqual(s.seen[7, 5], 200)
        self.assertEqual(s.snapshot()['opportunities'], 4000)
        self.assertEqual(s.pool, [(2, 7)])
        with self.assertRaises(ValueError):
            s.observe([7, 2, 1, 5, 4], range(5), range(5), (0, 7))

    def test_schedule_and_rng(self):
        s = sampler()
        fill(s)
        state = random.getstate()
        pairs = [pair for _, pair in s]
        self.assertEqual(state, random.getstate())
        self.assertEqual(pairs[:5000], [None] * 5000)
        self.assertEqual(pairs[5000:15000].count((2, 7)), 2000)
        self.assertEqual(pairs[15000:].count((2, 7)), 4500)
        self.assertEqual(pairs, [pair for _, pair in s])

    def test_fallback_and_min_exposure(self):
        s = sampler()
        for _ in range(9):
            s.observe(range(5), range(5), [1, 0, 2, 3, 4], None)
        s._refresh()
        self.assertFalse(any(pair for _, pair in s))
        s.observe(range(5), range(5), range(5), None)
        s._refresh()
        self.assertEqual(s.pool, [(0, 1)])

    def test_prefetch_uses_parent_feedback(self):
        s = sampler()
        s.edges = (0, 8, 16, 32)
        s.rates = (0, 1, 1)
        it = iter(torch.utils.data.DataLoader(s.dataset, sampler=s, batch_size=None,
                                              num_workers=2, prefetch_factor=2))
        self.assertEqual(next(it), [-1, -1])
        fill(s)
        for _ in range(7):
            self.assertEqual(next(it), [-1, -1])
        for _ in range(10):
            self.assertEqual(next(it), [2, 7])
