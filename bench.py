"""Decode speed of the int8 model on this machine, one frame at a time like a real player.

Usage: python bench.py [run]
"""

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from export import unpack
from model import Codec
from quantize import dequantize

WARMUP = 50


def load(run: str) -> Codec:
    """The int8 model exactly as the browser gets it."""
    header, tensors = unpack(Path(f"artifacts/{run}.bin").read_bytes())
    axes = {t["name"]: t["axis"] for t in header["tensors"]}
    codec = Codec(header["frames"], header["latent"], tuple(header["up"]), header.get("grid", 0), header["height"], header["width"])
    codec.load_state_dict({name: torch.from_numpy(dequantize(q, s, axes[name]).copy()) for name, (q, s) in tensors.items()})
    return codec.eval()


@torch.no_grad()
def frames_per_second(codec: Codec, dev: str) -> float:
    codec = codec.to(dev)
    count = codec.latents.num_embeddings
    for i in range(WARMUP):
        codec(torch.tensor([i], device=dev))
    sync = torch.mps.synchronize if dev == "mps" else (lambda: None)
    sync()
    start = time.perf_counter()
    for i in range(count):
        codec(torch.tensor([i], device=dev))
    sync()
    return count / (time.perf_counter() - start)


if __name__ == "__main__":
    import sys

    run = sys.argv[1] if len(sys.argv) > 1 else "base"
    codec = load(run)
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    result = {"run": run, "machine": platform.machine(), "processor": platform.processor() or platform.platform()}
    result |= {f"{dev}_fps": round(frames_per_second(codec, dev)) for dev in devices}
    Path(f"results/bench_{run}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
