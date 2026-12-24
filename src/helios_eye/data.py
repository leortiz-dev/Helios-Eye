"""MVTec AD directory reader: normal training images and labeled test samples."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
GOOD = "good"


@dataclass(frozen=True)
class TestSample:
    image_path: Path
    label: int  # 0 = normal, 1 = defective
    defect_type: str  # "good" for normal samples
    mask_path: Path | None  # None for normal samples


def validate_category(category_root: Path) -> None:
    """Raise FileNotFoundError if the MVTec layout is incomplete."""
    required = [category_root / "train" / GOOD, category_root / "test"]
    missing = [str(p) for p in required if not p.is_dir()]
    if missing:
        raise FileNotFoundError(f"MVTec layout incomplete, missing: {missing}")


def list_train_normals(category_root: Path) -> list[Path]:
    """Return the defect-free training images, sorted for reproducibility."""
    validate_category(category_root)
    return _images_in(category_root / "train" / GOOD)


def list_test_samples(category_root: Path) -> list[TestSample]:
    """Return every test image with its label and, for defects, its ground-truth mask."""
    validate_category(category_root)
    test_dir = category_root / "test"
    gt_dir = category_root / "ground_truth"

    samples: list[TestSample] = []
    for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        defect_type = defect_dir.name
        if defect_type == GOOD:
            for img in _images_in(defect_dir):
                samples.append(TestSample(img, 0, GOOD, None))
            continue

        for img in _images_in(defect_dir):
            mask = gt_dir / defect_type / f"{img.stem}_mask.png"
            if not mask.is_file():
                raise FileNotFoundError(f"missing ground-truth mask for {img}: {mask}")
            samples.append(TestSample(img, 1, defect_type, mask))
    return samples


def _images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)