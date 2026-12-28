from dataclasses import replace

import numpy as np
import pytest

from autocar_delivery.config import E2EPreprocessConfig
from autocar_delivery.preprocessing import crop_roi, flip_frame_and_steering, preprocess_e2e_frame

# Identity normalization and full ROI, so expected values are easy to read.
CFG = E2EPreprocessConfig(
    roi_top_ratio=0.0,
    roi_bottom_ratio=1.0,
    roi_left_ratio=0.0,
    roi_right_ratio=1.0,
    input_width=32,
    input_height=16,
    target_color_order="RGB",
    mean=(0.0, 0.0, 0.0),
    std=(1.0, 1.0, 1.0),
)


def solid(color, height=48, width=64) -> np.ndarray:
    return np.full((height, width, 3), color, dtype=np.uint8)


@pytest.mark.parametrize("size", [(48, 64), (8, 8), (8, 64)])
def test_output_shape_and_dtype(size):
    out = preprocess_e2e_frame(solid((1, 2, 3), *size), CFG)
    assert out.shape == (3, 16, 32)
    assert out.dtype == np.float32


def test_bgr_blue_maps_to_rgb_channel_2():
    out = preprocess_e2e_frame(solid((255, 0, 0)), CFG, "BGR")
    assert np.all(out[2] == 1.0)
    assert np.all(out[:2] == 0.0)


@pytest.mark.parametrize("order", ["RGB", "BGR"])
def test_matching_color_order_is_not_swapped(order):
    out = preprocess_e2e_frame(solid((255, 0, 0)), replace(CFG, target_color_order=order), order)
    assert np.all(out[0] == 1.0)
    assert np.all(out[1:] == 0.0)


def test_normalization_uses_target_channel_order():
    cfg = replace(CFG, mean=(0.1, 0.2, 0.3), std=(0.5, 0.25, 0.2))
    out = preprocess_e2e_frame(solid((51, 102, 204)), cfg, "BGR")
    # RGB is (0.8, 0.4, 0.2)
    np.testing.assert_allclose(out[:, 0, 0], [1.4, 0.8, -0.5], rtol=1e-5)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_float_image_is_taken_as_already_scaled(dtype):
    out = preprocess_e2e_frame(np.full((48, 64, 3), 0.5, dtype=dtype), CFG)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, 0.5)


@pytest.mark.parametrize("value", [255.0, -0.1, np.nan])
def test_float_image_outside_unit_range_is_rejected(value):
    with pytest.raises(ValueError, match="float"):
        preprocess_e2e_frame(np.full((48, 64, 3), value, dtype=np.float32), CFG)


def test_unsupported_dtype_is_rejected():
    with pytest.raises(ValueError, match="dtype"):
        preprocess_e2e_frame(np.zeros((48, 64, 3), dtype=np.int32), CFG)


def test_invalid_input_color_order_is_rejected():
    with pytest.raises(ValueError, match="color_order"):
        preprocess_e2e_frame(solid(0), CFG, "GBR")


def test_crop_roi_slices_expected_pixels():
    image = np.arange(100 * 200 * 3, dtype=np.int32).reshape(100, 200, 3)
    # 0.29 * 100 is 28.999... in floating point; the bound must still be 29.
    cfg = replace(
        CFG, roi_top_ratio=0.29, roi_bottom_ratio=0.9, roi_left_ratio=0.25, roi_right_ratio=0.75
    )
    np.testing.assert_array_equal(crop_roi(image, cfg), image[29:90, 50:150])


def test_preprocess_excludes_pixels_outside_roi():
    image = solid(0)
    image[:24] = 255
    out = preprocess_e2e_frame(image, replace(CFG, roi_top_ratio=0.5))
    assert np.all(out == 0.0)


def test_empty_crop_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        crop_roi(solid(0, 4, 4), replace(CFG, roi_top_ratio=0.5, roi_bottom_ratio=0.51))


@pytest.mark.parametrize("shape", [(48, 64), (48, 64, 1), (48, 64, 4), (3, 48, 64), (1, 48, 64, 3)])
@pytest.mark.parametrize("func", [crop_roi, preprocess_e2e_frame])
def test_invalid_image_shape_is_rejected(func, shape):
    with pytest.raises(ValueError, match="HWC"):
        func(np.zeros(shape, dtype=np.uint8), CFG)


def test_flip_mirrors_pixels_and_negates_steering():
    image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    flipped, steering = flip_frame_and_steering(image, 0.4)
    np.testing.assert_array_equal(flipped, image[:, ::-1])
    assert steering == -0.4


@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_flip_zero_steering_is_positive_zero(zero):
    _, steering = flip_frame_and_steering(solid(0), zero)
    assert str(steering) == "0.0"
