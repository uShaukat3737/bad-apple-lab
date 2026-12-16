import unittest

import numpy as np

from codec import decode, encode


class CodecRoundTrip(unittest.TestCase):
    def assert_round_trip(self, frames: np.ndarray) -> None:
        out = decode(encode(frames))
        self.assertEqual(out.shape, frames.shape)
        np.testing.assert_array_equal(out, frames)

    def test_edge_cases_survive_a_round_trip(self) -> None:
        self.assert_round_trip(np.zeros((0, 4, 6), np.uint8))
        self.assert_round_trip(np.zeros((3, 4, 6), np.uint8))
        self.assert_round_trip(np.ones((3, 4, 6), np.uint8))
        single = np.zeros((1, 4, 6), np.uint8)
        single[0, 2, 3] = 1
        self.assert_round_trip(single)

    def test_random_clips_survive_a_round_trip(self) -> None:
        rng = np.random.default_rng(0)
        self.assert_round_trip((rng.random((20, 48, 64)) > 0.5).astype(np.uint8))


if __name__ == "__main__":
    unittest.main()
