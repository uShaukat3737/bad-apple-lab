"""Quantizes the trained codec to int8 and writes the browser model file.

File layout (little-endian): b"BAPL" | uint32 header length | UTF-8 JSON header | padding to 4 bytes |
int8 tensors back to back, in header order. Each header tensor entry has name, shape, scale, offset.

Usage: python export.py   (reads artifacts/model.pt, writes artifacts/badapple.bin + test vectors)
"""

import json
import struct
from pathlib import Path

import numpy as np
import torch

from metrics import mean_iou
from model import KERNEL, LATENT, PADDING, SEED_CH, SEED_H, SEED_W, STRIDE, UP_CHANNELS, Codec
from quantize import dequantize, quantize

MAGIC = b"BAPL"
LENGTH = struct.Struct("<I")
ALIGN = 4
FPS = 12
VECTOR_FRAMES = (0, 1000, 2500)


def pack(header: dict, tensors: list[tuple[str, np.ndarray, float]]) -> bytes:
    entries, offset = [], 0
    for name, values, scale in tensors:
        entries.append({"name": name, "shape": list(values.shape), "scale": scale, "offset": offset})
        offset += values.size
    meta = json.dumps({**header, "tensors": entries}).encode()
    meta += b" " * (-(len(MAGIC) + LENGTH.size + len(meta)) % ALIGN)
    body = b"".join(values.astype(np.int8).tobytes() for _, values, _ in tensors)
    return MAGIC + LENGTH.pack(len(meta)) + meta + body


def unpack(blob: bytes) -> tuple[dict, dict[str, tuple[np.ndarray, float]]]:
    if len(blob) < len(MAGIC) + LENGTH.size or blob[:len(MAGIC)] != MAGIC:
        raise ValueError("not a Bad Apple model file")
    (size,) = LENGTH.unpack_from(blob, len(MAGIC))
    start = len(MAGIC) + LENGTH.size
    header = json.loads(blob[start:start + size])
    body = np.frombuffer(blob, np.int8, offset=start + size)
    tensors = {
        t["name"]: (body[t["offset"]:t["offset"] + int(np.prod(t["shape"]))].reshape(t["shape"]), t["scale"])
        for t in header["tensors"]
    }
    return header, tensors


def main() -> None:
    clip = np.load("data/frames.npy")
    codec = Codec(len(clip))
    codec.load_state_dict(torch.load("artifacts/model.pt", map_location="cpu"))
    state = {name: t.detach().numpy() for name, t in codec.state_dict().items()}
    quantized = [(name, *quantize(values)) for name, values in state.items()]
    codec.load_state_dict({name: torch.from_numpy(dequantize(q, s)) for name, q, s in quantized})

    with torch.no_grad():
        logits = codec(torch.arange(len(clip)))
    pred = (logits > 0).to(torch.uint8).numpy()
    header = {
        "version": 1, "fps": FPS, "frames": len(clip), "latent": LATENT, "seed": [SEED_CH, SEED_H, SEED_W],
        "up": list(UP_CHANNELS), "kernel": KERNEL, "stride": STRIDE, "padding": PADDING, "height": 48, "width": 64,
    }
    blob = pack(header, quantized)
    Path("artifacts/badapple.bin").write_bytes(blob)
    vectors = [{"index": i, "logits": np.round(logits[i].numpy().ravel(), 5).tolist()} for i in VECTOR_FRAMES]
    Path("artifacts/test_vectors.json").write_text(json.dumps(vectors))
    fp32_bytes = sum(v.size * 4 for v in state.values())
    result = {"fp32_bytes": fp32_bytes, "int8_file_bytes": len(blob), "int8_mean_iou": round(mean_iou(pred, clip), 4)}
    Path("results/quantize.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
