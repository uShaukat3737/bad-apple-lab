"""Symmetric per-tensor int8 quantization for the decoder weights and per-frame latents."""

import numpy as np

INT8_MAX = 127


def quantize(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Returns int8 values and the scale that maps them back: x ≈ q * scale."""
    peak = float(np.abs(x).max()) if x.size else 0.0
    scale = peak / INT8_MAX if peak > 0 else 1.0
    q = np.clip(np.round(x / scale), -INT8_MAX, INT8_MAX).astype(np.int8)
    return q, scale


def dequantize(q: np.ndarray, scale: float) -> np.ndarray:
    return q.astype(np.float32) * np.float32(scale)
