"""Fits the auto-decoder to data/frames.npy on Apple's MPS GPU (falls back to CPU).

Usage: python train.py [epochs]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from metrics import mean_iou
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


def train(epochs: int) -> dict:
    torch.manual_seed(SEED)
    dev = device()
    clip = np.load("data/frames.npy")
    target = torch.from_numpy(clip).float().to(dev)
    codec = Codec(len(clip)).to(dev)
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
    torch.save(codec.state_dict(), "artifacts/model.pt")
    return {
        "device": str(dev), "epochs": epochs, "train_seconds": round(time.time() - start, 1),
        "decoder_params": sum(p.numel() for p in codec.decoder.parameters()),
        "latent_values": codec.latents.weight.numel(),
        "fp32_mean_iou": round(mean_iou(pred, clip), 4),
        "fp32_pixel_accuracy": round(float((pred == clip).mean()), 4),
    }


if __name__ == "__main__":
    result = train(int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
    Path("results").mkdir(exist_ok=True)
    Path("results/train.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
