import unittest

import torch

from model import Codec


class CodecShapes(unittest.TestCase):
    def test_vector_and_grid_latents_both_decode_to_48x64(self) -> None:
        index = torch.tensor([0, 2])
        self.assertEqual(Codec(3, 16, (32, 16, 8, 1))(index).shape, (2, 48, 64))
        grid = Codec(3, 0, (64, 32, 16, 1), grid=2)
        self.assertEqual(grid(index).shape, (2, 48, 64))
        self.assertEqual(grid.latents.embedding_dim, 2 * 3 * 4)

    def test_an_extra_upsampling_stage_decodes_to_96x128(self) -> None:
        codec = Codec(3, 32, (32, 16, 8, 8, 1), height=96, width=128)
        self.assertEqual(codec(torch.tensor([1])).shape, (1, 96, 128))


if __name__ == "__main__":
    unittest.main()
