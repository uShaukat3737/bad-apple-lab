"""Turns the source video into 64x48 black-and-white frames at 12fps, saved as data/frames.npy.

Usage: python extract.py path/to/bad_apple.mp4
"""

import sys
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 64, 48
THRESHOLD = 128  # below this is silhouette (1), at or above is background (0)
KEEP_EVERY = 2  # 24fps source -> 12fps
OUT = Path("data/frames.npy")


def binarize(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return (small < THRESHOLD).astype(np.uint8)


def extract(video: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {video}")
    frames, index = [], 0
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        if index % KEEP_EVERY == 0:
            frames.append(binarize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
        index += 1
    capture.release()
    return np.stack(frames)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    clip = extract(Path(sys.argv[1]))
    OUT.parent.mkdir(exist_ok=True)
    np.save(OUT, clip)
    print(f"{clip.shape[0]} frames of {clip.shape[2]}x{clip.shape[1]} -> {OUT}")
