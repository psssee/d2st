import random
import unittest

import numpy as np
import torch

from datasets.base.segment_motion import (
    candidate_bins, decode_segment_motion, local_change, select_positions,
)


class SegmentMotionTest(unittest.TestCase):
    def test_lengths_and_bins(self):
        for length in range(1, 205):
            bins = candidate_bins(length, 8, 4)
            self.assertEqual(bins.shape[0], 8)
            self.assertLessEqual(bins.size, 32)
            self.assertTrue(np.all((bins >= 0) & (bins < length)))
            self.assertTrue(np.all(np.diff(bins.ravel()) >= (length >= 8)))
            if length >= 8:
                edges = np.arange(9) * length // 8
                self.assertTrue(np.all(bins >= edges[:-1, None]))
                self.assertTrue(np.all(bins < edges[1:, None]))
        with self.assertRaises(ValueError):
            candidate_bins(0, 8, 4)

    def test_global_flash_and_local_transition(self):
        frames = np.zeros((32, 32, 32, 3), np.uint8)
        frames[3] = 150
        np.testing.assert_allclose(local_change(frames), 0, atol=1e-4)
        frames[10:, 4:14, 4:14] = 200
        scores = local_change(frames).reshape(8, 4)
        self.assertIn(select_positions(scores, False)[2], (9, 10))
        self.assertGreater(scores.max(), 100)
        self.assertEqual(select_positions(scores, False)[5], 21)

    def test_repeatability_and_exploration(self):
        scores = np.tile([0, 0, 30, 0], (8, 1))
        random.seed(18)
        first = select_positions(scores, True)
        random.seed(18)
        np.testing.assert_array_equal(first, select_positions(scores, True))
        samples = np.stack([select_positions(scores, True) for _ in range(200)])
        self.assertGreater(np.mean(samples % 4 == 2), 0.5)
        self.assertEqual(len(np.unique(samples % 4)), 4)
        state = random.getstate()
        np.testing.assert_array_equal(select_positions(scores, False), np.arange(2, 32, 4))
        self.assertEqual(state, random.getstate())

    def test_decode_short_and_regular(self):
        class Reader:
            def __len__(self):
                return length

            def get_batch(self, indices):
                self.frames = torch.tensor(indices, dtype=torch.uint8)[:, None, None, None]
                self.frames = self.frames.expand(-1, 40, 50, 3).contiguous()
                return self

            def to_dlpack(self):
                return torch.utils.dlpack.to_dlpack(self.frames)

        for length in (1, 6, 8, 25, 32, 55):
            frames = decode_segment_motion(Reader(), 8, 4, False)
            self.assertEqual(tuple(frames.shape), (8, 40, 50, 3))
            self.assertEqual(frames.dtype, torch.uint8)
            idx = frames[:, 0, 0, 0].tolist()
            self.assertEqual(idx, sorted(idx))
            self.assertEqual(len(set(idx)), min(length, 8))


if __name__ == "__main__":
    unittest.main()
