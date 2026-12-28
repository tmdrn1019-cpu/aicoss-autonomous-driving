import math

import pytest

from autocar_delivery.config import ControlLimitsConfig
from autocar_delivery.safety import (
    apply_steering_sign,
    is_frame_fresh,
    make_stop_command,
    sanitize_and_clamp_command,
)
from autocar_delivery.types import ControlCommand, Detection


def limits(steering_sign: int = 1) -> ControlLimitsConfig:
    return ControlLimitsConfig(
        steering_min=-0.8,
        steering_max=0.9,
        throttle_min=0.1,
        throttle_max=0.6,
        steering_sign=steering_sign,
    )


def test_make_stop_command():
    assert make_stop_command() == ControlCommand(0.0, 0.0, True, 0.0, "failsafe")
    assert make_stop_command(2.0, "estop") == ControlCommand(0.0, 0.0, True, 2.0, "estop")


@pytest.mark.parametrize(
    ("steering", "throttle", "expected"),
    [(0.2, 0.3, (0.2, 0.3)), (5.0, 5.0, (0.9, 0.6)), (-5.0, -5.0, (-0.8, 0.1))],
)
@pytest.mark.parametrize("sign", [1, -1])
def test_clamps_to_bounds_without_applying_sign(steering, throttle, expected, sign):
    cmd = ControlCommand(steering, throttle, timestamp_s=1.5, source="e2e")
    assert sanitize_and_clamp_command(cmd, limits(sign)) == ControlCommand(
        *expected, brake=False, timestamp_s=1.5, source="e2e"
    )


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("field", ["steering", "throttle"])
@pytest.mark.parametrize("brake", [False, True])
def test_nonfinite_command_becomes_failsafe_stop(bad, field, brake):
    values = {"steering": 0.1, "throttle": 0.2, field: bad}
    cmd = ControlCommand(**values, brake=brake, timestamp_s=1.5, source="e2e")
    assert sanitize_and_clamp_command(cmd, limits()) == ControlCommand(
        0.0, 0.0, True, 1.5, "failsafe_nonfinite"
    )


def test_brake_forces_zero_steering_and_throttle():
    cmd = ControlCommand(0.5, 0.5, brake=True, timestamp_s=1.5, source="mission")
    assert sanitize_and_clamp_command(cmd, limits()) == ControlCommand(
        0.0, 0.0, True, 1.5, "mission"
    )


def test_apply_steering_sign():
    assert apply_steering_sign(0.4, limits(1)) == 0.4
    assert apply_steering_sign(0.4, limits(-1)) == -0.4


@pytest.mark.parametrize(
    ("frame_s", "now_s", "timeout_s", "expected"),
    [
        (10.0, 10.2, 0.5, True),
        (10.0, 10.0, 0.5, True),
        (10.0, 10.5, 0.5, True),
        (10.0, 10.51, 0.5, False),
        (10.1, 10.0, 0.5, False),
        (10.0, 10.0, 0.0, False),
        (10.0, 10.0, -1.0, False),
        *[
            args
            for bad in (math.nan, math.inf, -math.inf)
            for args in (
                (bad, 10.0, 0.5, False),
                (10.0, bad, 0.5, False),
                (10.0, 10.0, bad, False),
            )
        ],
    ],
)
def test_is_frame_fresh(frame_s, now_s, timeout_s, expected):
    assert is_frame_fresh(frame_s, now_s, timeout_s) is expected


def test_detection_ratios():
    det = Detection(0, "pickup_zone", 0.9, (10.0, 20.0, 60.0, 80.0), 200, 100)
    assert det.bottom_y_ratio == pytest.approx(0.8)
    assert det.area_ratio == pytest.approx(0.15)


def test_inverted_detection_box_has_zero_area():
    assert Detection(0, "pickup_zone", 0.9, (60.0, 80.0, 10.0, 20.0), 200, 100).area_ratio == 0.0
