
from __future__ import annotations

import math
from typing import Callable, Union

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import _functional_tensor as _FT
from torchvision.transforms.v2 import functional as F

ImageTensor = torch.Tensor


def _apply_geom_mask(
    mask: ImageTensor,
    transform_id: str,
    magnitude: float,
    interpolation: InterpolationMode = InterpolationMode.NEAREST,
) -> ImageTensor:
    fill: Union[int, float] = 0

    if transform_id == "Identity":
        return mask
    if transform_id == "ShearX":
        return F.affine(
            mask,
            angle=0.0,
            translate=[0, 0],
            scale=1.0,
            shear=[math.degrees(math.atan(magnitude)), 0.0],
            interpolation=interpolation,
            fill=fill,
            center=[0, 0],
        )
    if transform_id == "ShearY":
        return F.affine(
            mask,
            angle=0.0,
            translate=[0, 0],
            scale=1.0,
            shear=[0.0, math.degrees(math.atan(magnitude))],
            interpolation=interpolation,
            fill=fill,
            center=[0, 0],
        )
    if transform_id == "TranslateX":
        return F.affine(
            mask,
            angle=0.0,
            translate=[int(magnitude), 0],
            scale=1.0,
            interpolation=interpolation,
            shear=[0.0, 0.0],
            fill=fill,
        )
    if transform_id == "TranslateY":
        return F.affine(
            mask,
            angle=0.0,
            translate=[0, int(magnitude)],
            scale=1.0,
            interpolation=interpolation,
            shear=[0.0, 0.0],
            fill=fill,
        )
    if transform_id == "Rotate":
        return F.rotate(mask, angle=magnitude, interpolation=interpolation, fill=fill)
    raise ValueError(f"Unknown geom op: {transform_id}")


def _apply_photo_image(
    image: ImageTensor,
    transform_id: str,
    magnitude: float,
    interpolation: InterpolationMode,
) -> ImageTensor:
    """Fotometrija / ostalo — kao u torchvision._auto_augment."""
    fill = None  # nije korišteno u ovim granama

    if transform_id == "Identity":
        return image
    if transform_id == "Brightness":
        return F.adjust_brightness(image, brightness_factor=1.0 + magnitude)
    if transform_id == "Color":
        return F.adjust_saturation(image, saturation_factor=1.0 + magnitude)
    if transform_id == "Contrast":
        return F.adjust_contrast(image, contrast_factor=1.0 + magnitude)
    if transform_id == "Sharpness":
        return F.adjust_sharpness(image, sharpness_factor=1.0 + magnitude)
    if transform_id == "Posterize":
        return F.posterize(image, bits=int(magnitude))
    if transform_id == "Solarize":
        bound = _FT._max_value(image.dtype) if isinstance(image, torch.Tensor) else 255.0
        return F.solarize(image, threshold=bound * magnitude)
    if transform_id == "AutoContrast":
        return F.autocontrast(image)
    if transform_id == "Equalize":
        return F.equalize(image)
    if transform_id == "Invert":
        return F.invert(image)

    return image


def _apply_geom_image(
    image: ImageTensor,
    transform_id: str,
    magnitude: float,
    interpolation: InterpolationMode,
) -> ImageTensor:
    fill = 0
    if transform_id == "Identity":
        return image
    if transform_id == "ShearX":
        return F.affine(
            image,
            angle=0.0,
            translate=[0, 0],
            scale=1.0,
            shear=[math.degrees(math.atan(magnitude)), 0.0],
            interpolation=interpolation,
            fill=fill,
            center=[0, 0],
        )
    if transform_id == "ShearY":
        return F.affine(
            image,
            angle=0.0,
            translate=[0, 0],
            scale=1.0,
            shear=[0.0, math.degrees(math.atan(magnitude))],
            interpolation=interpolation,
            fill=fill,
            center=[0, 0],
        )
    if transform_id == "TranslateX":
        return F.affine(
            image,
            angle=0.0,
            translate=[int(magnitude), 0],
            scale=1.0,
            interpolation=interpolation,
            shear=[0.0, 0.0],
            fill=fill,
        )
    if transform_id == "TranslateY":
        return F.affine(
            image,
            angle=0.0,
            translate=[0, int(magnitude)],
            scale=1.0,
            interpolation=interpolation,
            shear=[0.0, 0.0],
            fill=fill,
        )
    if transform_id == "Rotate":
        return F.rotate(image, angle=magnitude, interpolation=interpolation, fill=fill)
    raise ValueError(f"Unknown geom op for image: {transform_id}")


_GEOM = {"Identity", "ShearX", "ShearY", "TranslateX", "TranslateY", "Rotate"}


class TrivialAugmentWideSegmentation:
   

    _AUGMENTATION_SPACE: dict[str, tuple[Callable, bool]] = {
        "Identity": (lambda num_bins, height, width: None, False),
        "ShearX": (lambda num_bins, height, width: torch.linspace(0.0, 0.99, num_bins), True),
        "ShearY": (lambda num_bins, height, width: torch.linspace(0.0, 0.99, num_bins), True),
        "TranslateX": (lambda num_bins, height, width: torch.linspace(0.0, 32.0, num_bins), True),
        "TranslateY": (lambda num_bins, height, width: torch.linspace(0.0, 32.0, num_bins), True),
        "Rotate": (lambda num_bins, height, width: torch.linspace(0.0, 135.0, num_bins), True),
        "Brightness": (lambda num_bins, height, width: torch.linspace(0.0, 0.99, num_bins), True),
        "Color": (lambda num_bins, height, width: torch.linspace(0.0, 0.99, num_bins), True),
        "Contrast": (lambda num_bins, height, width: torch.linspace(0.0, 0.99, num_bins), True),
        "Sharpness": (lambda num_bins, height, width: torch.linspace(0.0, 0.99, num_bins), True),
        "Posterize": (
            lambda num_bins, height, width: (8 - (torch.arange(num_bins) / ((num_bins - 1) / 6))).round().int(),
            False,
        ),
        "Solarize": (lambda num_bins, height, width: torch.linspace(1.0, 0.0, num_bins), False),
        "AutoContrast": (lambda num_bins, height, width: None, False),
        "Equalize": (lambda num_bins, height, width: None, False),
    }

    def __init__(
        self,
        num_magnitude_bins: int = 31,
        interpolation: Union[InterpolationMode, int] = InterpolationMode.NEAREST,
    ) -> None:
        self.num_magnitude_bins = num_magnitude_bins
        self.interpolation = interpolation

    @staticmethod
    def _get_random_item(
        dct: dict[str, tuple[Callable, bool]],
    ) -> tuple[str, tuple[Callable, bool]]:
        keys = tuple(dct.keys())
        key = keys[int(torch.randint(len(keys), ()))]
        return key, dct[key]

    def __call__(self, image_uint8: torch.Tensor, mask_uint8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
     
        if image_uint8.dtype != torch.uint8:
            raise TypeError("image_uint8 mora biti torch.uint8")
        if mask_uint8.dtype != torch.uint8:
            raise TypeError("mask_uint8 mora biti torch.uint8")

        h, w = int(image_uint8.shape[-2]), int(image_uint8.shape[-1])
        transform_id, (magnitudes_fn, signed) = self._get_random_item(self._AUGMENTATION_SPACE)

        magnitudes = magnitudes_fn(self.num_magnitude_bins, h, w)
        if magnitudes is not None:
            magnitude = float(magnitudes[int(torch.randint(self.num_magnitude_bins, ()))])
            if signed and torch.rand(()) <= 0.5:
                magnitude *= -1.0
        else:
            magnitude = 0.0

        img = image_uint8
        msk = mask_uint8

        if transform_id in _GEOM:
            img = _apply_geom_image(img, transform_id, magnitude, self.interpolation)
            msk = _apply_geom_mask(msk, transform_id, magnitude, InterpolationMode.NEAREST)
        else:
            img = _apply_photo_image(img, transform_id, magnitude, self.interpolation)

        return img, msk
