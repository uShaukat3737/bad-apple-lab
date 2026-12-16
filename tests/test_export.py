import unittest

import numpy as np

from export import pack, unpack


class ModelFile(unittest.TestCase):
    def test_rejects_a_file_that_is_not_a_model(self) -> None:
        with self.assertRaises(ValueError):
            unpack(b"nope" + bytes(16))
        with self.assertRaises(ValueError):
            unpack(b"")

    def test_header_and_tensors_round_trip(self) -> None:
        a = np.arange(-6, 6, dtype=np.int8).reshape(3, 4)
        b = np.array([7], dtype=np.int8)
        blob = pack({"fps": 12}, [("a", a, 0.5), ("b", b, 0.25)])
        header, tensors = unpack(blob)
        self.assertEqual(header["fps"], 12)
        np.testing.assert_array_equal(tensors["a"][0], a)
        self.assertEqual(tensors["a"][1], 0.5)
        np.testing.assert_array_equal(tensors["b"][0], b)

    def test_per_channel_scales_and_axis_round_trip(self) -> None:
        w = np.ones((2, 3), np.int8)
        blob = pack({}, [("w", w, np.array([0.5, 0.25, 2.0], np.float32), 1)])
        _, tensors = unpack(blob)
        values, scale = tensors["w"]
        np.testing.assert_allclose(scale, [0.5, 0.25, 2.0])
        header, _ = unpack(blob)
        self.assertEqual(header["tensors"][0]["axis"], 1)


if __name__ == "__main__":
    unittest.main()
