"""Auto-decoder: every frame owns a small learned latent; one tiny shared decoder turns it into a 64x48 frame.

The latents plus the decoder weights are the whole video. Only ops that are easy to port to plain
JavaScript are used: Linear, ReLU, ConvTranspose2d(kernel 4, stride 2, padding 1).
"""

import torch
from torch import nn

LATENT = 16
HEIGHT, WIDTH = 48, 64  # default frame size; each ConvTranspose stage doubles the seed up to this
UP_CHANNELS = (32, 16, 8, 1)
KERNEL, STRIDE, PADDING = 4, 2, 1
GRID_H, GRID_W = 3, 4  # grid latents: a 3x4 map per frame, upsampled x16 to 48x64


def _upsampler(channels: tuple[int, ...]) -> nn.Sequential:
    """ConvTranspose2d x2 stages between the given channel counts, ReLU between all but the last."""
    layers: list[nn.Module] = []
    for i, (cin, cout) in enumerate(zip(channels, channels[1:])):
        layers.append(nn.ConvTranspose2d(cin, cout, KERNEL, STRIDE, PADDING))
        if i < len(channels) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class Decoder(nn.Module):
    def __init__(self, latent: int = LATENT, up: tuple[int, ...] = UP_CHANNELS, height: int = HEIGHT, width: int = WIDTH) -> None:
        super().__init__()
        stages = len(up) - 1
        self.seed = (up[0], height >> stages, width >> stages)
        self.fc = nn.Linear(latent, up[0] * self.seed[1] * self.seed[2])
        self.up = _upsampler(up)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape (batch, height, width); sigmoid > 0.5 means silhouette."""
        seed = torch.relu(self.fc(z)).view(-1, *self.seed)
        return self.up(seed).squeeze(1)


class GridDecoder(nn.Module):
    """No Linear layer: the latent is already a small spatial map, so every stage is a ConvTranspose2d."""

    def __init__(self, grid: int, up: tuple[int, ...]) -> None:
        super().__init__()
        self.grid = grid
        self.up = _upsampler((grid, *up))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.up(z.view(-1, self.grid, GRID_H, GRID_W)).squeeze(1)


class Codec(nn.Module):
    def __init__(
        self, frames: int, latent: int = LATENT, up: tuple[int, ...] = UP_CHANNELS, grid: int = 0,
        height: int = HEIGHT, width: int = WIDTH,
    ) -> None:
        super().__init__()
        self.latents = nn.Embedding(frames, grid * GRID_H * GRID_W if grid else latent)
        nn.init.normal_(self.latents.weight, std=0.01)
        self.decoder: nn.Module = GridDecoder(grid, up) if grid else Decoder(latent, up, height, width)

    def forward(self, index: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.latents(index))
