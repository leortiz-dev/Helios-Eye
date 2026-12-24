import pytest
import torch

from helios_eye.scoring import image_score, patch_scores_to_map, smooth_map, upsample_map


def test_patch_scores_reshape_to_grid():
    flat = torch.arange(12, dtype=torch.float32)
    grid = patch_scores_to_map(flat, 3, 4)
    assert grid.shape == (3, 4)
    assert grid[1, 2].item() == 6.0


def test_reshape_rejects_wrong_count():
    with pytest.raises(ValueError):
        patch_scores_to_map(torch.zeros(10), 3, 4)


def test_upsample_produces_requested_size():
    m = torch.rand(32, 32)
    assert upsample_map(m, 256, 256).shape == (256, 256)


def test_zero_sigma_is_identity():
    m = torch.rand(16, 16)
    assert torch.equal(smooth_map(m, 0.0), m)


def test_smoothing_lowers_isolated_peak():
    m = torch.zeros(32, 32)
    m[16, 16] = 1.0
    smoothed = smooth_map(m, sigma=2.0)
    assert smoothed.max().item() < 1.0
    assert smoothed.sum().item() == pytest.approx(1.0, rel=1e-3)


def test_negative_sigma_rejected():
    with pytest.raises(ValueError):
        smooth_map(torch.zeros(4, 4), sigma=-1.0)


def test_image_score_is_map_maximum():
    m = torch.tensor([[0.1, 0.9], [0.2, 0.3]])
    assert image_score(m) == pytest.approx(0.9)


def test_image_score_rejects_empty():
    with pytest.raises(ValueError):
        image_score(torch.empty(0, 0))