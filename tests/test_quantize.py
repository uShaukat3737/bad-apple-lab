import unittest

import numpy as np

from quantize import dequantize, quantize


class Int8Quantization(unittest.TestCase):
    def test_all_zero_tensor_has_a_safe_scale(self) -> None:
        q, scale = quantize(np.zeros((3, 4), np.float32))
        self.assertGreater(scale, 0)
        np.testing.assert_array_equal(dequantize(q, scale), np.zeros((3, 4), np.float32))

    def test_error_is_within_half_a_step(self) -> None:
        x = np.random.default_rng(1).normal(size=(100, 16)).astype(np.float32)
        q, scale = quantize(x)
        self.assertEqual(q.dtype, np.int8)
        self.assertLessEqual(np.abs(dequantize(q, scale) - x).max(), scale / 2 + 1e-6)

    def test_per_channel_scales_follow_the_axis_and_survive_a_dead_channel(self) -> None:
        x = np.random.default_rng(2).normal(size=(8, 5)).astype(np.float32)
        x[:, 3] = 0.0
        x[:, 0] *= 50
        q, scales = quantize(x, axis=1)
        self.assertEqual(scales.shape, (5,))
        self.assertTrue((scales > 0).all())
        err = np.abs(dequantize(q, scales, axis=1) - x)
        self.assertTrue((err <= scales / 2 + 1e-6).all())
        self.assertLess(scales[1], scales[0])


if __name__ == "__main__":
    unittest.main()
