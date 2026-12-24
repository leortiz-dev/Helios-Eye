"""PatchCore feature extractor: local patch descriptors from intermediate WideResNet-50 layers."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SUPPORTED_LAYERS = ("layer1", "layer2", "layer3")


def build_transform(image_size: int) -> transforms.Compose:
    """Resize to a square input and normalize with ImageNet statistics."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class PatchFeatureExtractor(nn.Module):
    """Extracts one descriptor per spatial location by fusing several backbone layers.

    Each layer is locally averaged over a ``neighborhood x neighborhood`` window, which
    makes each descriptor reflect its surrounding context, as in PatchCore. Shallower
    layers are upsampled to the resolution of the largest map and concatenated.
    """

    def __init__(
        self,
        layers: Sequence[str] = ("layer2", "layer3"),
        neighborhood: int = 3,
        pretrained: bool = True,
        device: str | torch.device = "cuda",
    ) -> None:
        super().__init__()
        layers = tuple(layers)
        if not layers:
            raise ValueError("at least one layer is required")
        unknown = set(layers) - set(SUPPORTED_LAYERS)
        if unknown:
            raise ValueError(f"unsupported layers: {sorted(unknown)}")
        if neighborhood < 1 or neighborhood % 2 == 0:
            raise ValueError("neighborhood must be a positive odd integer")

        weights = models.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.wide_resnet50_2(weights=weights).eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self.layers = layers
        self.neighborhood = neighborhood
        self._captured: dict[str, torch.Tensor] = {}
        for name in layers:
            getattr(self.backbone, name).register_forward_hook(self._make_hook(name))

        self.to(device)

    def _make_hook(self, name: str):
        def hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            self._captured[name] = output

        return hook

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """Return patch descriptors of shape (B, h*w, D) and the spatial grid (h, w)."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"expected (B, 3, H, W) input, got {tuple(images.shape)}")

        self._captured.clear()
        self.backbone(images.to(self.device_of_model))

        maps = []
        for name in self.layers:
            fmap = self._captured[name]
            fmap = F.avg_pool2d(
                fmap, kernel_size=self.neighborhood, stride=1, padding=self.neighborhood // 2
            )
            maps.append(fmap)

        target_h, target_w = max((m.shape[-2:] for m in maps), key=lambda s: s[0] * s[1])
        aligned = [
            m
            if m.shape[-2:] == (target_h, target_w)
            else F.interpolate(m, size=(target_h, target_w), mode="bilinear", align_corners=False)
            for m in maps
        ]

        fused = torch.cat(aligned, dim=1)
        b, d, h, w = fused.shape
        patches = fused.permute(0, 2, 3, 1).reshape(b, h * w, d)
        return patches, (h, w)

    @property
    def device_of_model(self) -> torch.device:
        return next(self.backbone.parameters()).device

    @property
    def feature_dim(self) -> int:
        """Channel count of the fused descriptor, computed from the backbone's layers."""
        channels = {"layer1": 256, "layer2": 512, "layer3": 1024}
        return sum(channels[name] for name in self.layers)