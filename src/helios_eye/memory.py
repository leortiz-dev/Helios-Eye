"""PatchCore memory bank: nearest-neighbor anomaly scores over normal patch features."""

from __future__ import annotations

import torch


class PatchMemoryBank:
    """Stores normal patch features and scores queries by distance to their nearest neighbor.

    Distances are computed in chunks of queries so that large test sets do not exhaust
    device memory.
    """

    def __init__(self, device: str | torch.device = "cpu", chunk_size: int = 4096) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.device = torch.device(device)
        self.chunk_size = chunk_size
        self._memory: torch.Tensor | None = None

    @property
    def is_fitted(self) -> bool:
        return self._memory is not None

    @property
    def size(self) -> int:
        return 0 if self._memory is None else self._memory.shape[0]

    def fit(self, features: torch.Tensor) -> PatchMemoryBank:
        if features.ndim != 2:
            raise ValueError(f"features must be 2-D (N, D), got shape {tuple(features.shape)}")
        if features.shape[0] == 0:
            raise ValueError("cannot fit an empty memory bank")
        self._memory = features.to(device=self.device, dtype=torch.float32)
        return self

    @torch.no_grad()
    def score(self, queries: torch.Tensor) -> torch.Tensor:
        """Return the distance from each query row to its nearest memory row, shape (M,)."""
        if self._memory is None:
            raise RuntimeError("memory bank is empty; call fit() first")
        if queries.ndim != 2:
            raise ValueError(f"queries must be 2-D (M, D), got shape {tuple(queries.shape)}")
        if queries.shape[1] != self._memory.shape[1]:
            raise ValueError(
                f"dimension mismatch: queries have {queries.shape[1]}, "
                f"memory has {self._memory.shape[1]}"
            )

        q = queries.to(device=self.device, dtype=torch.float32)
        out = torch.empty(q.shape[0], device=self.device)
        for start in range(0, q.shape[0], self.chunk_size):
            block = q[start : start + self.chunk_size]
            out[start : start + block.shape[0]] = torch.cdist(
                block, self._memory, compute_mode="donot_use_mm_for_euclid_dist"
            ).min(dim=1).values
            return out