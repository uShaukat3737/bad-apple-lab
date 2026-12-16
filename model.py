"""Auto-decoder: every frame owns a small learned latent; one tiny shared decoder turns it into a 64x48 frame.

The latents plus the decoder weights are the whole video. Only ops that are easy to port to plain
JavaScript are used: Linear, ReLU, ConvTranspose2d(kernel 4, stride 2, padding 1).
"""

import torch
from torch import nn

LATENT = 16
SEED_CH, SEED_H, SEED_W = 32, 6, 8  # 6x8 seed, upsampled x8 to 48x64
UP_CHANNELS = (32, 16, 8, 1)
KERNEL, STRIDE, PADDING = 4, 2, 1


class Decoder(nn.Module):
    def __init__(self, latent: int = LATENT) -> None:
        super().__init__()
        self.fc = nn.Linear(latent, SEED_CH * SEED_H * SEED_W)
        layers: list[nn.Module] = []
        for i, (cin, cout) in enumerate(zip(UP_CHANNELS, UP_CHANNELS[1:])):
            layers.append(nn.ConvTranspose2d(cin, cout, KERNEL, STRIDE, PADDING))
            if i < len(UP_CHANNELS) - 2:
                layers.append(nn.ReLU())
        self.up = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape (batch, 48, 64); sigmoid > 0.5 means silhouette."""
        seed = torch.relu(self.fc(z)).view(-1, SEED_CH, SEED_H, SEED_W)
        return self.up(seed).squeeze(1)


class Codec(nn.Module):
    def __init__(self, frames: int, latent: int = LATENT) -> None:
        super().__init__()
        self.latents = nn.Embedding(frames, latent)
        nn.init.normal_(self.latents.weight, std=0.01)
        self.decoder = Decoder(latent)

    def forward(self, index: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.latents(index))
