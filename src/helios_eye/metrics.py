"""Evaluation metrics: image-level and pixel-level AUROC for anomaly detection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUROC over image-level scores. labels: 1 = defective, 0 = normal."""
    labels = np.asarray(labels).astype(int).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    _check_pair(labels, scores)
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    """AUROC over all pixels. masks: binary (N, H, W), maps: float (N, H, W)."""
    masks = np.asarray(masks).astype(int)
    maps = np.asarray(maps, dtype=float)
    if masks.shape != maps.shape:
        raise ValueError(f"shape mismatch: masks {masks.shape} vs maps {maps.shape}")
    flat_labels = masks.ravel()
    flat_scores = maps.ravel()
    _check_pair(flat_labels, flat_scores)
    return float(roc_auc_score(flat_labels, flat_scores))


def _check_pair(labels: np.ndarray, scores: np.ndarray) -> None:
    if labels.shape != scores.shape:
        raise ValueError(f"shape mismatch: labels {labels.shape} vs scores {scores.shape}")
    if len(np.unique(labels)) < 2:
        raise ValueError("AUROC needs both normal (0) and defective (1) samples")