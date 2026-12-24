from pathlib import Path

import pytest

from helios_eye.config import CoresetConfig, ExperimentConfig, ModelConfig


def test_loads_yaml_and_converts_layers_to_tuple(tmp_path: Path):
    cfg_file = tmp_path / "exp.yaml"
    cfg_file.write_text(
        "category: bottle\n"
        "data_root: data\n"
        "model:\n  layers: [layer2, layer3]\n"
        "coreset:\n  ratio: 0.25\n",
        encoding="utf-8",
    )
    cfg = ExperimentConfig.from_yaml(cfg_file)
    assert cfg.category == "bottle"
    assert cfg.model.layers == ("layer2", "layer3")
    assert cfg.coreset.ratio == 0.25


@pytest.mark.parametrize("ratio", [0.0, -0.1, 1.5])
def test_invalid_coreset_ratio_is_rejected(ratio):
    with pytest.raises(ValueError):
        CoresetConfig(ratio=ratio)


def test_even_neighborhood_is_rejected():
    with pytest.raises(ValueError):
        ModelConfig(neighborhood=4)