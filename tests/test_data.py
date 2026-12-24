from pathlib import Path

import pytest

from helios_eye.data import GOOD, list_test_samples, list_train_normals, validate_category


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


@pytest.fixture
def mvtec_root(tmp_path: Path) -> Path:
    root = tmp_path / "bottle"
    _touch(root / "train" / GOOD / "000.png")
    _touch(root / "train" / GOOD / "001.png")
    _touch(root / "test" / GOOD / "010.png")
    _touch(root / "test" / "broken_large" / "000.png")
    _touch(root / "ground_truth" / "broken_large" / "000_mask.png")
    return root


def test_lists_only_good_training_images_sorted(mvtec_root: Path):
    names = [p.name for p in list_train_normals(mvtec_root)]
    assert names == ["000.png", "001.png"]


def test_test_samples_have_labels_and_masks(mvtec_root: Path):
    samples = {s.image_path.name: s for s in list_test_samples(mvtec_root)}

    normal = samples["010.png"]
    assert normal.label == 0
    assert normal.defect_type == GOOD
    assert normal.mask_path is None

    defect = samples["000.png"]
    assert defect.label == 1
    assert defect.defect_type == "broken_large"
    assert defect.mask_path is not None
    assert defect.mask_path.name == "000_mask.png"


def test_missing_mask_is_an_error(tmp_path: Path):
    root = tmp_path / "bottle"
    _touch(root / "train" / GOOD / "000.png")
    _touch(root / "test" / "crack" / "005.png")
    with pytest.raises(FileNotFoundError, match="ground-truth mask"):
        list_test_samples(root)


def test_incomplete_layout_is_an_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="layout incomplete"):
        validate_category(tmp_path / "does_not_exist")


def test_non_image_files_are_ignored(mvtec_root: Path):
    _touch(mvtec_root / "train" / GOOD / "notes.txt")
    names = [p.name for p in list_train_normals(mvtec_root)]
    assert "notes.txt" not in names