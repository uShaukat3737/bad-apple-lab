import unittest

import numpy as np

from extract import binarize


class Binarize(unittest.TestCase):
    def test_white_is_background_and_black_is_silhouette(self) -> None:
        np.testing.assert_array_equal(binarize(np.full((720, 960), 255, np.uint8)), np.zeros((48, 64), np.uint8))
        np.testing.assert_array_equal(binarize(np.zeros((720, 960), np.uint8)), np.ones((48, 64), np.uint8))

    def test_threshold_boundary_and_output_shape(self) -> None:
        self.assertEqual(binarize(np.full((720, 960), 128, np.uint8)).max(), 0)
        self.assertEqual(binarize(np.full((720, 960), 127, np.uint8)).min(), 1)
        left_dark = np.full((720, 960), 255, np.uint8)
        left_dark[:, :480] = 0
        out = binarize(left_dark)
        self.assertEqual(out.shape, (48, 64))
        self.assertEqual(out[:, :32].min(), 1)
        self.assertEqual(out[:, 32:].max(), 0)

    def test_custom_output_size(self) -> None:
        self.assertEqual(binarize(np.zeros((720, 960), np.uint8), (128, 96)).shape, (96, 128))


if __name__ == "__main__":
    unittest.main()
