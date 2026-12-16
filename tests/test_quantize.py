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


if __name__ == "__main__":
    unittest.main()
