"""Quantizes the trained codec to int8 and writes the browser model file.

File layout (little-endian): b"BAPL" | uint32 header length | UTF-8 JSON header | padding to 4 bytes |
int8 tensors back to back, in header order. Each header tensor entry has name, shape, offset, scale and axis:
axis null means one float scale; otherwise `scale` is a list with one entry per slice along `axis`.

Usage: python export.py [run]   (reads artifacts/<run>.pt, writes artifacts/<run>.bin + test vectors)
"""

import json
import struct
from pathlib import Path

import numpy as np
import torch

from metrics import mean_iou
from model import GRID_H, GRID_W, KERNEL, PADDING, STRIDE, Codec
from train import load_clip, load_codec
from quantize import dequantize, quantize

MAGIC = b"BAPL"
LENGTH = struct.Struct("<I")
ALIGN = 4
FPS = 12
VECTOR_FRAMES = (0, 1000, 2500)


def pack(header: dict, tensors: list[tuple]) -> bytes:
    """`tensors` holds (name, int8 values, scale) or (name, int8 values, scales, axis) tuples."""
    entries, offset = [], 0
    for name, values, scale, *rest in tensors:
        axis = rest[0] if rest else None
        scale = float(scale) if axis is None else [float(v) for v in scale]
        entries.append({"name": name, "shape": list(values.shape), "scale": scale, "axis": axis, "offset": offset})
        offset += values.size
    meta = json.dumps({**header, "tensors": entries}).encode()
    meta += b" " * (-(len(MAGIC) + LENGTH.size + len(meta)) % ALIGN)
    body = b"".join(values.astype(np.int8).tobytes() for _, values, *_ in tensors)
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


def channel_axis(name: str) -> int | None:
    """One scale per latent dim, per Linear input and per ConvTranspose output (all axis 1); biases share one.

    Per-output scales on the Linear layer were measured at +0.0015 IoU for ~30KB of extra scales: not worth it.
    """
    return None if name.endswith("bias") else 1


FLIP_TO_DARK, FLIP_TO_LIGHT = 0.75, 0.25  # border share of dark pixels; the gap stops flicker on borderline frames


def dark_background_ranges(clip: np.ndarray) -> list[list[int]]:
    """[start, end) frame ranges whose background is dark (1). The player inverts those so the character is always lit."""
    border = np.concatenate([clip[:, 0, :], clip[:, -1, :], clip[:, :, 0], clip[:, :, -1]], axis=1).mean(axis=1)
    ranges: list[list[int]] = []
    dark = bool(len(border)) and border[0] > 0.5
    for i, share in enumerate(border):
        dark = share > FLIP_TO_LIGHT if dark else share > FLIP_TO_DARK
        if not dark:
            continue
        if ranges and ranges[-1][1] == i:
            ranges[-1][1] = i + 1
        else:
            ranges.append([i, i + 1])
    return ranges


def quantize_state(codec: Codec) -> list[tuple]:
    state = {name: t.detach().cpu().numpy() for name, t in codec.state_dict().items()}
    return [(name, *quantize(values, channel_axis(name)), channel_axis(name)) for name, values in state.items()]


def load_quantized(codec: Codec, quantized: list[tuple]) -> Codec:
    codec.load_state_dict({name: torch.from_numpy(dequantize(q, s, axis)) for name, q, s, axis in quantized})
    return codec


def main(run: str) -> None:
    codec, config = load_codec(run)
    clip = load_clip(config)
    fp32_bytes = sum(t.numel() * 4 for t in codec.state_dict().values())
    quantized = quantize_state(codec)
    load_quantized(codec, quantized)

    with torch.no_grad():
        logits = codec(torch.arange(len(clip)))
    pred = (logits > 0).to(torch.uint8).numpy()
    header = {
        "version": 1, "fps": FPS, "frames": len(clip), "latent": config["latent"], "grid": config.get("grid", 0),
        "seed": [config["grid"], GRID_H, GRID_W] if config["grid"] else list(codec.decoder.seed),
        "dark_ranges": dark_background_ranges(clip),
        "up": config["up"], "kernel": KERNEL, "stride": STRIDE, "padding": PADDING, "height": config["height"], "width": config["width"],
    }
    blob = pack(header, quantized)
    Path(f"artifacts/{run}.bin").write_bytes(blob)
    vectors = [{"index": i, "logits": np.round(logits[i].numpy().ravel(), 5).tolist()} for i in VECTOR_FRAMES]
    Path(f"artifacts/{run}_test_vectors.json").write_text(json.dumps(vectors))
    result = {"run": run, "fp32_bytes": fp32_bytes, "int8_file_bytes": len(blob), "int8_mean_iou": round(mean_iou(pred, clip), 4)}
    Path(f"results/quantize_{run}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "base")
