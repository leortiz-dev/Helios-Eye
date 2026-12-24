import pytest
import torch

from helios_eye.coreset import greedy_coreset


def test_returns_requested_number_of_unique_valid_indices():
    feats = torch.randn(200, 64)
    idx = greedy_coreset(feats, n_select=20, seed=1)
    assert idx.shape == (20,)
    assert len(set(idx.tolist())) == 20
    assert idx.min() >= 0 and idx.max() < 200


def test_full_selection_returns_all_rows():
    feats = torch.randn(10, 4)
    idx = greedy_coreset(feats, n_select=10)
    assert sorted(idx.tolist()) == list(range(10))


def test_same_seed_gives_same_selection():
    feats = torch.randn(300, 32)
    a = greedy_coreset(feats, n_select=30, seed=7)
    b = greedy_coreset(feats, n_select=30, seed=7)
    assert torch.equal(a, b)


def test_isolated_outlier_is_always_selected():
    # A tight cluster around the origin plus one far-away point.
    cluster = torch.randn(500, 16) * 0.01
    outlier = torch.full((1, 16), 100.0)
    feats = torch.cat([cluster, outlier])
    idx = greedy_coreset(feats, n_select=5, seed=3)
    assert 500 in idx.tolist()


@pytest.mark.parametrize("bad", [0, -1])
def test_rejects_non_positive_n_select(bad):
    with pytest.raises(ValueError):
        greedy_coreset(torch.randn(10, 4), n_select=bad)


def test_rejects_non_2d_input():
    with pytest.raises(ValueError):
        greedy_coreset(torch.randn(10, 4, 2), n_select=3)