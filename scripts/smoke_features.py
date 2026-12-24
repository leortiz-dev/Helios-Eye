"""Smoke test: load pretrained WideResNet-50 on CUDA and extract features for one image."""

from __future__ import annotations

import argparse
import time

import torch
from PIL import Image

from helios_eye.features import PatchFeatureExtractor, build_transform


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Path to an image. If omitted, uses random noise.")
    parser.add_argument("--image-size", type=int, default=256)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    if device == "cuda":
        print(f"gpu:    {torch.cuda.get_device_name(0)}")

    extractor = PatchFeatureExtractor(device=device)

    if args.image:
        img = Image.open(args.image).convert("RGB")
        x = build_transform(args.image_size)(img).unsqueeze(0)
    else:
        x = torch.randn(1, 3, args.image_size, args.image_size)

    x = x.to(device)
    extractor(x)  # warm-up, so timing excludes CUDA initialization
    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    patches, (h, w) = extractor(x)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    print(f"grid:   {h}x{w} = {h * w} patches")
    print(f"shape:  {tuple(patches.shape)}")
    print(f"time:   {elapsed * 1000:.1f} ms")
    if device == "cuda":
        print(f"vram:   {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()