import unittest

import numpy as np

from export import dark_background_ranges


class DarkBackgroundRanges(unittest.TestCase):
    def test_empty_clip_has_no_ranges(self) -> None:
        self.assertEqual(dark_background_ranges(np.zeros((0, 96, 128), np.uint8)), [])

    def test_all_dark_clip_is_one_range(self) -> None:
        self.assertEqual(dark_background_ranges(np.ones((5, 4, 4), np.uint8)), [[0, 5]])

    def test_borderline_frames_do_not_flip_until_clearly_past_the_band(self) -> None:
        borders = [1.0, 0.4, 0.6, 0.3, 0.2, 0.6, 0.7, 0.8, 0.3]
        clip = np.stack([np.full((4, 4), b) for b in borders])
        self.assertEqual(dark_background_ranges(clip), [[0, 4], [7, 9]])


if __name__ == "__main__":
    unittest.main()
