"""Symmetric int8 quantization, per tensor or per channel, for the decoder weights and per-frame latents."""

import numpy as np

INT8_MAX = 127


def _expand(scales: np.ndarray, ndim: int, axis: int) -> np.ndarray:
    shape = [1] * ndim
    shape[axis] = -1
    return scales.reshape(shape)


def quantize(x: np.ndarray, axis: int | None = None):
    """Returns int8 values and the scale(s) mapping them back: x ≈ q * scale.

    With `axis`, each slice along that axis gets its own scale (an array); otherwise one float.
    """
    if axis is None:
        peak = float(np.abs(x).max()) if x.size else 0.0
        scale = peak / INT8_MAX if peak > 0 else 1.0
        return np.clip(np.round(x / scale), -INT8_MAX, INT8_MAX).astype(np.int8), scale
    others = tuple(i for i in range(x.ndim) if i != axis)
    peaks = np.abs(x).max(axis=others)
    scales = np.where(peaks > 0, peaks / INT8_MAX, 1.0).astype(np.float32)
    q = np.clip(np.round(x / _expand(scales, x.ndim, axis)), -INT8_MAX, INT8_MAX).astype(np.int8)
    return q, scales


def dequantize(q: np.ndarray, scale, axis: int | None = None) -> np.ndarray:
    if axis is None:
        return q.astype(np.float32) * np.float32(scale)
    return q.astype(np.float32) * _expand(np.asarray(scale, np.float32), q.ndim, axis)
