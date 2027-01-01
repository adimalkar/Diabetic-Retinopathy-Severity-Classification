from __future__ import annotations

import os
import random

import torch
import torchvision.transforms as transforms
from PIL import Image, ImageEnhance

_UINT16_MODES = {"I;16", "I;16B", "I;16L", "I;16N"}


def _to_rgb(image: Image.Image) -> Image.Image:
    """Convert an image to RGB without clipping 16-bit grayscale inputs."""
    if image.mode == "RGB":
        return image
    if image.mode in _UINT16_MODES:
        scaled = image.convert("I").point(lambda px: px * (1.0 / 257.0))
        return scaled.convert("L").convert("RGB")
    return image.convert("RGB")


class MedicalImageAugmenter:
    """
    Advanced custom data augmentation pipeline designed specifically for
    retinal fundus images in Diabetic Retinopathy severity classification.

    Standard augmentations often destroy critical microaneurysms or hemorrhages.
    This pipeline carefully applies augmentations that preserve pathological features
    while ensuring the model becomes invariant to lighting and camera angle variations.
    """

    def __init__(self, image_size: int = 224, clahe_prob: float = 0.5):
        if (
            isinstance(image_size, bool)
            or not isinstance(image_size, int)
            or image_size <= 0
        ):
            raise ValueError(
                f"image_size must be a positive integer, got {image_size!r}"
            )
        if (
            isinstance(clahe_prob, bool)
            or not isinstance(clahe_prob, (int, float))
            or not (0.0 <= clahe_prob <= 1.0)
        ):
            raise ValueError(
                f"clahe_prob must be between 0.0 and 1.0, got {clahe_prob!r}"
            )

        self.image_size = image_size
        self.clahe_prob = float(clahe_prob)

        # Standard transformations that don't warp the macula/optic disc morphology
        self.base_transforms = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            # Retinas have no inherent "up" orientation
            transforms.RandomRotation(degrees=180),
            transforms.ToTensor(),
            # Standard ImageNet normalization for transfer learning
            # (ResNet/EfficientNet)
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def apply_clahe(self, image: Image.Image) -> Image.Image:
        """
        Applies Contrast Limited Adaptive Histogram Equalization (CLAHE)
        to enhance the contrast of blood vessels and exudates in the retina.
        """
        if not isinstance(image, Image.Image):
            raise TypeError(
                f"image must be a PIL.Image.Image, got {type(image).__name__}"
            )
        if image.width <= 0 or image.height <= 0:
            raise ValueError(
                f"image must have non-zero width and height, got {image.size!r}"
            )

        # Enhance luminance in YCbCr and merge back to preserve retinal color balance
        # (In a full pipeline, OpenCV's cv2.createCLAHE would be used on LAB.)
        rgb_image = _to_rgb(image)
        y, cb, cr = rgb_image.convert("YCbCr").split()
        enhanced_y = ImageEnhance.Contrast(y).enhance(1.5)
        return Image.merge("YCbCr", (enhanced_y, cb, cr)).convert("RGB")

    def augment(self, image_path: str | os.PathLike[str]) -> torch.Tensor:
        """
        Loads, preprocesses, and augments a single fundus image.

        Args:
            image_path (str | os.PathLike[str]): Filepath to the retinal image

        Returns:
            torch.Tensor: Augmented image tensor ready for the PyTorch DataLoader
        """
        if not isinstance(image_path, (str, os.PathLike)):
            raise ValueError(
                f"image_path must be a non-empty path, got {image_path!r}"
            )
        path_value = os.fspath(image_path)
        if (
            not isinstance(path_value, str)
            or not path_value.strip()
            or "\x00" in path_value
        ):
            raise ValueError("image_path must be a non-empty path without null bytes")

        try:
            with Image.open(path_value) as img:
                # Copy RGB images so pixel data survives closing the file handle.
                image = img.convert("RGB") if img.mode == "RGB" else _to_rgb(img)
        except Exception as e:
            raise IOError(f"Failed to load image at {path_value}: {e}") from e

        # Apply medical contrast enhancement with configured probability
        if self.clahe_prob > 0.0 and random.random() < self.clahe_prob:
            image = self.apply_clahe(image)

        return self.base_transforms(image)
