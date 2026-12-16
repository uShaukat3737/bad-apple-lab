"""Baseline codec: XOR each frame with the previous one, run-length encode the changes, then zlib.

This is the non-neural comparison point for the learned decoder.
"""

import struct
import zlib

import numpy as np

HEADER = struct.Struct("<III")  # frame count, height, width
VARINT_MASK = 0x7F
VARINT_MORE = 0x80


def _write_varint(value: int, out: bytearray) -> None:
    while value > VARINT_MASK:
        out.append((value & VARINT_MASK) | VARINT_MORE)
        value >>= 7
    out.append(value)


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & VARINT_MASK) << shift
        if not byte & VARINT_MORE:
            return value, pos
        shift += 7


def _runs(bits: np.ndarray) -> list[int]:
    """Alternating run lengths over a flat 0/1 array, always starting with a run of zeros (maybe empty)."""
    edges = np.flatnonzero(np.diff(bits)) + 1
    bounds = np.concatenate(([0], edges, [bits.size]))
    runs = np.diff(bounds).tolist()
    return [0, *runs] if bits.size and bits[0] == 1 else runs


def encode(frames: np.ndarray) -> bytes:
    count, height, width = frames.shape
    out = bytearray(HEADER.pack(count, height, width))
    prev = np.zeros((height, width), np.uint8)
    for frame in frames:
        runs = _runs((frame ^ prev).ravel())
        _write_varint(len(runs), out)
        for run in runs:
            _write_varint(run, out)
        prev = frame
    return zlib.compress(bytes(out), level=9)


def decode(blob: bytes) -> np.ndarray:
    data = zlib.decompress(blob)
    count, height, width = HEADER.unpack_from(data)
    pos = HEADER.size
    frames = np.zeros((count, height, width), np.uint8)
    prev = np.zeros(height * width, np.uint8)
    for i in range(count):
        n_runs, pos = _read_varint(data, pos)
        diff = np.zeros(height * width, np.uint8)
        cursor, bit = 0, 0
        for _ in range(n_runs):
            run, pos = _read_varint(data, pos)
            diff[cursor:cursor + run] = bit
            cursor += run
            bit ^= 1
        prev = prev ^ diff
        frames[i] = prev.reshape(height, width)
    return frames


if __name__ == "__main__":
    import json
    from pathlib import Path

    import sys

    from extract import frames_path

    size = sys.argv[1] if len(sys.argv) > 1 else "64x48"
    clip = np.load(frames_path(*(int(v) for v in size.split("x"))))
    blob = encode(clip)
    assert np.array_equal(decode(blob), clip), "baseline must be lossless"
    result = {"size": size, "frames": int(clip.shape[0]), "raw_bits_bytes": int(clip.size // 8), "rle_zlib_bytes": len(blob)}
    Path("results").mkdir(exist_ok=True)
    Path(f"results/baseline_{size}.json" if size != "64x48" else "results/baseline.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
