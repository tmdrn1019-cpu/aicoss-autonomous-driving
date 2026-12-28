"""Training-only domain-generalization augmentations.

Nothing here moves the image horizontally or rotates it: that would need a matching steering
correction. Mirroring lives in preprocessing.flip_frame_and_steering.
"""

import math
import random
from dataclasses import astuple, dataclass, replace

import cv2
import numpy as np

from autocar_delivery.config import E2EPreprocessConfig

MIN_ROI_SPAN = 0.05


@dataclass(frozen=True)
class AugmentConfig:
    """Augmentation strengths; 0 disables each one.

    brightness, contrast and saturation use a random factor in [1 - delta, 1 + delta].
    """

    brightness_delta: float = 0.0
    contrast_delta: float = 0.0
    saturation_delta: float = 0.0
    hue_delta: float = 0.0  # fraction of the hue wheel, at most 0.5
    blur_prob: float = 0.0
    roi_vertical_jitter_ratio: float = 0.0  # fraction of the frame height, below 0.5

    def __post_init__(self) -> None:
        for name in ("brightness_delta", "contrast_delta", "saturation_delta"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {value}")
        if not 0.0 <= self.hue_delta <= 0.5:
            raise ValueError(f"hue_delta must be in [0, 0.5], got {self.hue_delta}")
        if not 0.0 <= self.blur_prob <= 1.0:
            raise ValueError(f"blur_prob must be in [0, 1], got {self.blur_prob}")
        if not 0.0 <= self.roi_vertical_jitter_ratio < 0.5:
            raise ValueError(
                f"roi_vertical_jitter_ratio must be in [0, 0.5), got {self.roi_vertical_jitter_ratio}"
            )

    @property
    def enabled(self) -> bool:
        return any(value > 0.0 for value in astuple(self))


def _to_uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _random_factor(delta: float, rng: random.Random) -> float:
    return rng.uniform(max(0.0, 1.0 - delta), 1.0 + delta)


def apply_image_augmentations(
    image_bgr: np.ndarray, cfg: AugmentConfig, rng: random.Random
) -> np.ndarray:
    """Randomly change brightness, contrast, saturation, hue and sharpness of a uint8 image."""
    image = image_bgr
    if cfg.brightness_delta > 0.0 or cfg.contrast_delta > 0.0:
        values = image.astype(np.float32) * _random_factor(cfg.brightness_delta, rng)
        mean = values.mean()
        image = _to_uint8((values - mean) * _random_factor(cfg.contrast_delta, rng) + mean)
    if cfg.saturation_delta > 0.0 or cfg.hue_delta > 0.0:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        shift = round(rng.uniform(-cfg.hue_delta, cfg.hue_delta) * 180)
        hsv[..., 0] = (hsv[..., 0].astype(np.int16) + shift) % 180
        hsv[..., 1] = _to_uint8(
            hsv[..., 1].astype(np.float32) * _random_factor(cfg.saturation_delta, rng)
        )
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if cfg.blur_prob > 0.0 and rng.random() < cfg.blur_prob:
        size = rng.choice((3, 5))
        image = cv2.GaussianBlur(image, (size, size), 0)
    return image


def jitter_roi_config(
    preprocess_cfg: E2EPreprocessConfig, max_vertical_delta: float, rng: random.Random
) -> E2EPreprocessConfig:
    """Shift the ROI vertically by a random amount.

    Each edge stops at the frame border on its own, so an ROI that touches the bottom (the
    default) still moves its top edge both ways. The span never drops below MIN_ROI_SPAN, or
    below the original span if that is smaller.
    """
    if max_vertical_delta <= 0.0:
        return preprocess_cfg
    delta = rng.uniform(-max_vertical_delta, max_vertical_delta)
    top, bottom = preprocess_cfg.roi_top_ratio, preprocess_cfg.roi_bottom_ratio
    min_span = min(MIN_ROI_SPAN, bottom - top)
    new_top = min(max(top + delta, 0.0), 1.0 - min_span)
    new_bottom = min(max(bottom + delta, new_top + min_span), 1.0)
    return replace(preprocess_cfg, roi_top_ratio=new_top, roi_bottom_ratio=new_bottom)
