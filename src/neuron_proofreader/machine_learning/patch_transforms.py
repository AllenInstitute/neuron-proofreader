"""Preprocess paired raw microscopy and skeleton masks, in ZYX order.

Unlike ImageTransforms, which expects percentile-scaled patches, these
transforms start from raw intensity. Supplying a NumPy generator enables
training augmentation. With no generator the same pipeline is deterministic.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SpatialTransform:
    """A single sampled view, applied identically to image and mask."""

    crop: Tuple[slice, slice, slice]
    flips: Tuple[int, ...] = ()
    turns: int = 0

    @classmethod
    def sample(cls, window, shape, max_shift, rng):
        """Center the crop, optionally shifting and rotating it in XY."""
        if len(window) != 3 or len(shape) != 3:
            raise ValueError("Expected 3D windows and crops")

        # Limit translations to the available margin on each axis.
        crop = []
        for size, target in zip(window, shape):
            if not 0 < target <= size:
                raise ValueError(f"Crop {shape} does not fit window {window}")
            start = (size - target) // 2
            limit = min(start, max_shift)
            if rng is not None and limit > 0:
                start += int(rng.integers(-limit, limit + 1))
            crop.append(slice(start, start + target))

        # Do not exchange the lower-resolution Z axis with X or Y.
        if rng is None:
            return cls(tuple(crop))
        flips = tuple(axis for axis in range(3) if rng.random() < 0.5)
        turns = int(rng.integers(4))
        if shape[1] != shape[2]:
            turns -= turns % 2
        return cls(tuple(crop), flips, turns)

    def __call__(self, volume: np.ndarray) -> np.ndarray:
        """Apply the sampled crop, reflections and quarter turns as views."""
        view = volume[self.crop]
        if self.flips:
            view = np.flip(view, axis=self.flips)
        if self.turns:
            view = np.rot90(view, self.turns, axes=(1, 2))
        return view


@dataclass(frozen=True)
class IntensityAugmentation:
    """Perturb standardized, linear image intensities before compression."""

    offset_jitter: float = 0.4
    scale_jitter: float = 0.5
    bias_field_max: float = 0.15
    noise_std_max: float = 0.15
    blur_prob: float = 0.25
    blur_sigma_range: Tuple[float, float] = (0.3, 0.8)

    def __call__(
        self, image: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Apply contrast, illumination, noise and blur to the image only."""
        # Vary the background estimate and gain.
        if self.offset_jitter or self.scale_jitter:
            offset = float(
                rng.uniform(-self.offset_jitter, self.offset_jitter)
            )
            gain = np.exp(rng.uniform(-self.scale_jitter, self.scale_jitter))
            image = (image - offset) / np.float32(gain)

        # Simulate uneven illumination, sensor noise and optical blur.
        if self.bias_field_max:
            image = image + self.bias_field(image.shape, rng)
        if self.noise_std_max:
            std = rng.uniform(0, self.noise_std_max)
            if std > 0:
                image = image + rng.normal(0, std, image.shape).astype(
                    np.float32
                )
        if self.blur_prob and rng.random() < self.blur_prob:
            image = gaussian_filter(
                image, sigma=rng.uniform(*self.blur_sigma_range)
            )
        return image

    def bias_field(self, shape, rng: np.random.Generator) -> np.ndarray:
        """Interpolate a coarse zero-mean illumination field over the patch."""
        amp = rng.uniform(0, self.bias_field_max)
        field = rng.uniform(-amp, amp, size=(1, 1, 4, 4, 4)).astype(np.float32)
        field -= field.mean()
        return F.interpolate(
            torch.from_numpy(field),
            size=shape,
            mode="trilinear",
            align_corners=True,
        )[0, 0].numpy()


@dataclass(frozen=True)
class AdaptiveAsinh:
    """Mask-free microscopy normalization with optional training noise."""

    augment: IntensityAugmentation = IntensityAugmentation()
    z_dropout_prob: float = 0.1

    def __call__(
        self, raw: np.ndarray, rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        """Compute asinh((I - p50) / (4 * max(p90 - p50, 1)))."""
        # Estimate background from positive voxels, excluding zero padding.
        image = np.ascontiguousarray(raw, dtype=np.float32)
        positive = image[image > 0]
        median, high = (
            np.percentile(positive, (50, 90)) if positive.size else (0, 0)
        )
        image = (image - np.float32(median)) / np.float32(
            max(high - median, 1)
        )

        # Perturb linear intensities before compressing the dynamic range.
        if rng is not None:
            image = self.augment(image, rng)
        image = np.arcsinh(image / np.float32(4))

        # Simulate missing sections in normalized space, not in the mask.
        if rng is not None and rng.random() < self.z_dropout_prob:
            span = int(rng.integers(1, 3))
            start = int(rng.integers(image.shape[0]))
            stop = start + span
            image[start:stop] = 0
        return image


@dataclass(frozen=True)
class PatchTransform:
    """Build a float32 [intensity, mask] patch from matching raw windows."""

    shape: Tuple[int, int, int]
    max_shift: int = 5
    intensity: AdaptiveAsinh = AdaptiveAsinh()

    def __call__(
        self,
        raw: np.ndarray,
        mask: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Use a centered crop for evaluation or a random view for training."""
        if raw.shape != mask.shape:
            raise ValueError("Raw image and mask must have matching shapes")
        view = SpatialTransform.sample(
            raw.shape, self.shape, self.max_shift, rng
        )
        image = self.intensity(view(raw), rng)
        return np.stack((image, view(mask).astype(np.float32, copy=False)))
