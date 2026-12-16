"""Writes results/preview.png: original frames (top) above the int8 model's decode (bottom), scaled up.

Usage: python preview.py [run]
"""

import cv2
import numpy as np
import torch

from bench import load
from train import load_clip, load_config

SAMPLES = (60, 400, 800, 1200, 1700, 2200, 2700, 3300)
SCALE = 4
GAP = 4


def main(run: str) -> None:
    clip = load_clip(load_config(run))
    with torch.no_grad():
        decoded = (load(run)(torch.tensor(SAMPLES)) > 0).to(torch.uint8).numpy()

    def row(frames: np.ndarray) -> np.ndarray:
        tiles = [np.pad(255 * (1 - f), GAP // 2, constant_values=128) for f in frames]
        return np.hstack(tiles)

    grid = np.vstack([row(clip[list(SAMPLES)]), row(decoded)]).astype(np.uint8)
    big = cv2.resize(grid, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(f"results/preview_{run}.png", big)
    print(f"results/preview_{run}.png")


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "base")
