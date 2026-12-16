"""Turns the source video into black-and-white frames at 12fps, saved as data/frames_<W>x<H>.npy.

Usage: python extract.py path/to/bad_apple.mp4 [WIDTHxHEIGHT]   (default 64x48)
"""

import sys
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 64, 48
THRESHOLD = 128  # below this is silhouette (1), at or above is background (0)
KEEP_EVERY = 2  # 24fps source -> 12fps


def frames_path(width: int, height: int) -> Path:
    return Path(f"data/frames_{width}x{height}.npy")


def binarize(gray: np.ndarray, size: tuple[int, int] = (WIDTH, HEIGHT)) -> np.ndarray:
    """`size` is (width, height), as OpenCV takes it."""
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return (small < THRESHOLD).astype(np.uint8)


def extract(video: Path, size: tuple[int, int]) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {video}")
    frames, index = [], 0
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        if index % KEEP_EVERY == 0:
            frames.append(binarize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), size))
        index += 1
    capture.release()
    return np.stack(frames)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    width, height = (int(v) for v in (sys.argv[2] if len(sys.argv) == 3 else f"{WIDTH}x{HEIGHT}").split("x"))
    clip = extract(Path(sys.argv[1]), (width, height))
    out = frames_path(width, height)
    out.parent.mkdir(exist_ok=True)
    np.save(out, clip)
    print(f"{clip.shape[0]} frames of {width}x{height} -> {out}")
