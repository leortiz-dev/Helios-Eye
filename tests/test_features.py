import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from helios_eye.features import PatchFeatureExtractor  # noqa: E402


@pytest.fixture(scope="module")
def extractor():
    return PatchFeatureExtractor(
        layers=("layer2", "layer3"), neighborhood=3, pretrained=False, device="cpu"
    )


def test_output_shape_fuses_both_layers(extractor):
    x = torch.randn(2, 3, 64, 64)
    patches, (h, w) = extractor(x)
    # layer2 at 64 px gives an 8x8 grid; layer3 is upsampled to match.
    assert (h, w) == (8, 8)
    assert patches.shape == (2, 64, extractor.feature_dim)
    assert extractor.feature_dim == 512 + 1024


def test_extraction_is_deterministic_in_eval_mode(extractor):
    x = torch.randn(1, 3, 64, 64)
    a, _ = extractor(x)
    b, _ = extractor(x)
    assert torch.allclose(a, b)


def test_rejects_wrong_channel_count(extractor):
    with pytest.raises(ValueError):
        extractor(torch.randn(1, 1, 64, 64))


def test_rejects_unknown_layer():
    with pytest.raises(ValueError):
        PatchFeatureExtractor(layers=("layer9",), pretrained=False, device="cpu")


def test_rejects_even_neighborhood():
    with pytest.raises(ValueError):
        PatchFeatureExtractor(neighborhood=4, pretrained=False, device="cpu")