import pytest
import torch

from helios_eye.memory import PatchMemoryBank


def test_query_identical_to_memory_row_has_zero_distance():
    mem = torch.randn(50, 8)
    bank = PatchMemoryBank().fit(mem)
    scores = bank.score(mem[:5])
    assert torch.allclose(scores, torch.zeros(5), atol=1e-5)


def test_distance_matches_manual_nearest_neighbor():
    mem = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    bank = PatchMemoryBank().fit(mem)
    scores = bank.score(torch.tensor([[3.0, 4.0]]))
    assert torch.allclose(scores, torch.tensor([5.0]), atol=1e-5)


def test_chunked_and_unchunked_scores_agree():
    torch.manual_seed(0)
    mem = torch.randn(200, 16)
    queries = torch.randn(1000, 16)
    full = PatchMemoryBank(chunk_size=10_000).fit(mem).score(queries)
    chunked = PatchMemoryBank(chunk_size=37).fit(mem).score(queries)
    assert torch.allclose(full, chunked, atol=1e-5)


def test_far_query_scores_higher_than_normal_query():
    mem = torch.randn(300, 8)
    bank = PatchMemoryBank().fit(mem)
    normal = bank.score(mem[:1])
    anomalous = bank.score(torch.full((1, 8), 50.0))
    assert anomalous.item() > normal.item()


def test_score_before_fit_raises():
    with pytest.raises(RuntimeError):
        PatchMemoryBank().score(torch.randn(3, 4))


def test_fit_rejects_empty_memory():
    with pytest.raises(ValueError):
        PatchMemoryBank().fit(torch.empty(0, 4))


def test_dimension_mismatch_raises():
    bank = PatchMemoryBank().fit(torch.randn(10, 4))
    with pytest.raises(ValueError):
        bank.score(torch.randn(3, 5))


def test_rejects_non_positive_chunk_size():
    with pytest.raises(ValueError):
        PatchMemoryBank(chunk_size=0)