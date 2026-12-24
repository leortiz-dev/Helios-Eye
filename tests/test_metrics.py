import numpy as np
import pytest

from helios_eye.metrics import image_auroc, pixel_auroc


def test_perfect_separation_gives_auroc_one():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert image_auroc(labels, scores) == pytest.approx(1.0)


def test_inverted_scores_give_auroc_zero():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    assert image_auroc(labels, scores) == pytest.approx(0.0)


def test_random_scores_are_near_chance():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=2000)
    scores = rng.random(2000)
    assert 0.45 < image_auroc(labels, scores) < 0.55


def test_single_class_is_rejected():
    with pytest.raises(ValueError):
        image_auroc(np.zeros(5), np.random.rand(5))


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError):
        image_auroc(np.array([0, 1]), np.array([0.1, 0.2, 0.3]))


def test_pixel_auroc_with_perfect_map():
    masks = np.zeros((2, 8, 8), dtype=int)
    masks[0, 2:4, 2:4] = 1
    maps = masks.astype(float) + 0.01 * np.random.rand(2, 8, 8)
    assert pixel_auroc(masks, maps) == pytest.approx(1.0)


def test_pixel_auroc_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        pixel_auroc(np.zeros((2, 4, 4)), np.zeros((2, 4, 5)))