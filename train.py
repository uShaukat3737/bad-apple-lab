"""Fits the auto-decoder to data/frames_<size>.npy on Apple's MPS GPU (falls back to CPU).

Usage: python train.py RUN --latent 16 --up 32,16,8,1 --epochs 1500 [--size 128x96] [--grid 2]
One ConvTranspose stage per extra --up entry; each doubles the resolution.
Writes artifacts/RUN.pt, artifacts/RUN.json (config) and results/train_RUN.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from metrics import mean_iou
from extract import frames_path
from model import Codec

BATCH = 256
LR = 3e-3
SEED = 0


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def predict(codec: Codec, count: int, dev: torch.device) -> np.ndarray:
    logits = codec(torch.arange(count, device=dev))
    return (logits > 0).to(torch.uint8).cpu().numpy()  # logit > 0  <=>  sigmoid > 0.5


def load_config(run: str) -> dict:
    config = json.loads(Path(f"artifacts/{run}.json").read_text())
    return {"width": 64, "height": 48, "grid": 0, **config}  # runs from before --size are 64x48


def load_clip(config: dict) -> np.ndarray:
    return np.load(frames_path(config["width"], config["height"]))


def load_codec(run: str) -> tuple[Codec, dict]:
    config = load_config(run)
    codec = Codec(config["frames"], config["latent"], tuple(config["up"]), config["grid"], config["height"], config["width"])
    codec.load_state_dict(torch.load(f"artifacts/{run}.pt", map_location="cpu"))
    return codec.eval(), config


def train(run: str, latent: int, up: tuple[int, ...], epochs: int, grid: int = 0, size: tuple[int, int] = (64, 48)) -> dict:
    torch.manual_seed(SEED)
    dev = device()
    clip = np.load(frames_path(*size))
    target = torch.from_numpy(clip).float().to(dev)
    codec = Codec(len(clip), latent, up, grid, height=size[1], width=size[0]).to(dev)
    opt = torch.optim.Adam(codec.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    start = time.time()
    for epoch in range(epochs):
        for batch in torch.randperm(len(clip), device=dev).split(BATCH):
            opt.zero_grad()
            loss = loss_fn(codec(batch), target[batch])
            loss.backward()
            opt.step()
        sched.step()
        if epoch % 100 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:5d}  loss {loss.item():.4f}  iou {mean_iou(predict(codec, len(clip), dev), clip):.4f}")
    pred = predict(codec, len(clip), dev)
    Path("artifacts").mkdir(exist_ok=True)
    torch.save(codec.state_dict(), f"artifacts/{run}.pt")
    config = {"frames": len(clip), "latent": codec.latents.embedding_dim, "up": list(up), "grid": grid, "width": size[0], "height": size[1]}
    Path(f"artifacts/{run}.json").write_text(json.dumps(config) + "\n")
    return {
        "run": run, **config, "device": str(dev), "epochs": epochs, "train_seconds": round(time.time() - start, 1),
        "decoder_params": sum(p.numel() for p in codec.decoder.parameters()),
        "latent_values": codec.latents.weight.numel(),
        "fp32_mean_iou": round(mean_iou(pred, clip), 4),
        "fp32_pixel_accuracy": round(float((pred == clip).mean()), 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--latent", type=int, default=16)
    parser.add_argument("--up", default="32,16,8,1")
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--grid", type=int, default=0)
    parser.add_argument("--size", default="64x48")
    args = parser.parse_args()
    result = train(args.run, args.latent, tuple(int(c) for c in args.up.split(",")), args.epochs, args.grid, tuple(int(v) for v in args.size.split("x")))
    Path("results").mkdir(exist_ok=True)
    Path(f"results/train_{args.run}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
