import unittest

import numpy as np

from metrics import mean_iou


class MeanIoU(unittest.TestCase):
    def test_empty_frames_count_as_perfect_and_misses_as_zero(self) -> None:
        empty = np.zeros((2, 4, 4), np.uint8)
        self.assertEqual(mean_iou(empty, empty), 1.0)
        full = np.ones((2, 4, 4), np.uint8)
        self.assertEqual(mean_iou(empty, full), 0.0)

    def test_partial_overlap_is_averaged_per_frame(self) -> None:
        target = np.zeros((2, 2, 2), np.uint8)
        target[:, 0, :] = 1  # top row on both frames
        pred = target.copy()
        pred[1] = [[1, 0], [0, 0]]  # frame 1: half the silhouette
        self.assertAlmostEqual(mean_iou(pred, target), (1.0 + 0.5) / 2)


if __name__ == "__main__":
    unittest.main()
