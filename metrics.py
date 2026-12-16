"""Per-frame intersection-over-union of the silhouette, averaged over the clip."""

import numpy as np


def mean_iou(pred: np.ndarray, target: np.ndarray) -> float:
    axes = tuple(range(1, pred.ndim))
    inter = np.logical_and(pred, target).sum(axis=axes)
    union = np.logical_or(pred, target).sum(axis=axes)
    per_frame = np.where(union == 0, 1.0, inter / np.maximum(union, 1))
    return float(per_frame.mean())
