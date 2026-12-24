"""Greedy k-center coreset selection used to shrink the PatchCore memory bank."""

from __future__ import annotations

import torch


@torch.no_grad()
def greedy_coreset(
    features: torch.Tensor,
    n_select: int,
    projection_dim: int = 128,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Return indices of ``n_select`` rows that maximally cover ``features``.

    Distances are computed on a random projection of dimension ``projection_dim``
    (Johnson-Lindenstrauss), which preserves relative distances at a fraction of the cost.
    """
    if features.ndim != 2:
        raise ValueError(f"features must be 2-D (N, D), got shape {tuple(features.shape)}")
    if n_select <= 0:
        raise ValueError("n_select must be positive")

    n, d = features.shape
    if n_select >= n:
        return torch.arange(n, device=features.device)

    work_device = torch.device(device) if device is not None else features.device
    x = features.to(work_device)

    generator = torch.Generator().manual_seed(seed)
    if projection_dim < d:
        projection = torch.randn(d, projection_dim, generator=generator)
        projection = (projection / projection_dim**0.5).to(work_device)
        z = x @ projection
    else:
        z = x

    selected = torch.empty(n_select, dtype=torch.long, device=work_device)
    first = int(torch.randint(n, (1,), generator=generator))
    selected[0] = first
    min_dist = torch.cdist(z, z[first : first + 1]).squeeze(1)

    for i in range(1, n_select):
        nxt = int(torch.argmax(min_dist))
        selected[i] = nxt
        min_dist = torch.minimum(min_dist, torch.cdist(z, z[nxt : nxt + 1]).squeeze(1))

    return selected.to(features.device)