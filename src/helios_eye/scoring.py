"""Turn patch-level distances into pixel-level anomaly maps and image-level scores."""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter


def patch_scores_to_map(scores: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Reshape flat patch scores (h*w,) into a spatial map (h, w)."""
    if scores.ndim != 1:
        raise ValueError(f"scores must be 1-D, got shape {tuple(scores.shape)}")
    if scores.numel() != h * w:
        raise ValueError(f"expected {h * w} scores for a {h}x{w} grid, got {scores.numel()}")
    return scores.reshape(h, w)


def upsample_map(anomaly_map: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """Bilinearly resize a (h, w) map to (out_h, out_w)."""
    if anomaly_map.ndim != 2:
        raise ValueError(f"anomaly_map must be 2-D, got shape {tuple(anomaly_map.shape)}")
    x = anomaly_map[None, None].float()
    up = torch.nn.functional.interpolate(
        x, size=(out_h, out_w), mode="bilinear", align_corners=False
    )
    return up[0, 0]


def smooth_map(anomaly_map: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian-smooth a map. sigma == 0 returns the input unchanged."""
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if sigma == 0:
        return anomaly_map
    smoothed = gaussian_filter(anomaly_map.detach().cpu().numpy(), sigma=sigma)
    return torch.from_numpy(np.ascontiguousarray(smoothed))


def image_score(anomaly_map: torch.Tensor) -> float:
    """Image-level anomaly score: the maximum value of the (smoothed) map."""
    if anomaly_map.numel() == 0:
        raise ValueError("anomaly_map is empty")
    return float(anomaly_map.max())