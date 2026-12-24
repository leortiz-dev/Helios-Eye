"""Typed experiment configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    backbone: str = "wide_resnet50_2"
    layers: tuple[str, ...] = ("layer2", "layer3")
    image_size: int = 256
    neighborhood: int = 3

    def __post_init__(self) -> None:
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if self.neighborhood % 2 == 0 or self.neighborhood < 1:
            raise ValueError("neighborhood must be a positive odd integer")


@dataclass(frozen=True)
class CoresetConfig:
    ratio: float = 0.1
    projection_dim: int = 128

    def __post_init__(self) -> None:
        if not 0.0 < self.ratio <= 1.0:
            raise ValueError("coreset ratio must be in (0, 1]")
        if self.projection_dim <= 0:
            raise ValueError("projection_dim must be positive")


@dataclass(frozen=True)
class ScoringConfig:
    smoothing_sigma: float = 4.0

    def __post_init__(self) -> None:
        if self.smoothing_sigma < 0:
            raise ValueError("smoothing_sigma must be >= 0")


@dataclass(frozen=True)
class ExperimentConfig:
    category: str
    data_root: Path
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    coreset: CoresetConfig = field(default_factory=CoresetConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        model_raw = dict(raw.get("model", {}))
        if "layers" in model_raw:
            model_raw["layers"] = tuple(model_raw["layers"])
        return cls(
            category=raw["category"],
            data_root=Path(raw["data_root"]),
            seed=int(raw.get("seed", 0)),
            model=ModelConfig(**model_raw),
            coreset=CoresetConfig(**raw.get("coreset", {})),
            scoring=ScoringConfig(**raw.get("scoring", {})),
        )