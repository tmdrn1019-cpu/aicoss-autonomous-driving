"""E2E preprocessing shared by training and on-vehicle inference."""

import cv2
import numpy as np

from autocar_delivery.config import COLOR_ORDERS, E2EPreprocessConfig


def crop_roi(image: np.ndarray, cfg: E2EPreprocessConfig) -> np.ndarray:
    """Return the configured ROI as a view of an HWC 3-channel image."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an HWC image with 3 channels, got shape {image.shape}")
    height, width = image.shape[:2]
    # round, not int: 0.29 * 100 is 28.999... in floating point.
    y1, y2 = round(height * cfg.roi_top_ratio), round(height * cfg.roi_bottom_ratio)
    x1, x2 = round(width * cfg.roi_left_ratio), round(width * cfg.roi_right_ratio)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError(f"ROI crop is empty for image shape {image.shape}")
    return crop


def preprocess_e2e_frame(
    image: np.ndarray, cfg: E2EPreprocessConfig, input_color_order: str = "BGR"
) -> np.ndarray:
    """Return a normalized float32 CHW model input.

    uint8 images are scaled from [0, 255]; float images must already be in [0, 1].
    """
    if input_color_order not in COLOR_ORDERS:
        raise ValueError(f"input_color_order must be one of {COLOR_ORDERS}")
    crop = crop_roi(image, cfg)
    is_uint8 = crop.dtype == np.uint8
    if not is_uint8:
        if not np.issubdtype(crop.dtype, np.floating):
            raise ValueError(f"image dtype must be uint8 or float, got {crop.dtype}")
        if not (crop.min() >= 0.0 and crop.max() <= 1.0):  # also rejects NaN
            raise ValueError("float image values must be in [0, 1]")
        crop = crop.astype(np.float32)

    upscaling = cfg.input_width > crop.shape[1] or cfg.input_height > crop.shape[0]
    resized = cv2.resize(
        crop,
        (cfg.input_width, cfg.input_height),
        interpolation=cv2.INTER_LINEAR if upscaling else cv2.INTER_AREA,
    )
    if input_color_order != cfg.target_color_order:
        resized = resized[:, :, ::-1]
    scaled = resized.astype(np.float32)
    if is_uint8:
        scaled /= 255.0
    normalized = (scaled - np.float32(cfg.mean)) / np.float32(cfg.std)
    return np.ascontiguousarray(normalized.transpose(2, 0, 1))


def flip_frame_and_steering(image: np.ndarray, steering: float) -> tuple[np.ndarray, float]:
    """Mirror a frame horizontally and negate its steering label."""
    # 0.0 - x rather than -x, so straight driving stays 0.0 instead of -0.0.
    return cv2.flip(image, 1), 0.0 - float(steering)
