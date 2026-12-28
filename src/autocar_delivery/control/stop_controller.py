"""Stop-zone matching and the logical-to-actuator command boundary."""

import math
from dataclasses import replace

from autocar_delivery.config import ControlLimitsConfig, MissionConfig
from autocar_delivery.safety import apply_steering_sign, sanitize_and_clamp_command
from autocar_delivery.types import ControlCommand, Detection


def is_valid_detection(det: Detection) -> bool:
    """Return whether a detection has a positive frame size and only finite values."""
    if det.frame_width <= 0 or det.frame_height <= 0:
        return False
    return all(map(math.isfinite, (det.confidence, *det.bbox_xyxy)))


def matches_target_zone(det: Detection, target_class_id: int, cfg: MissionConfig) -> bool:
    """Return whether a valid detection is the target zone, confident and close enough."""
    return (
        is_valid_detection(det)
        and det.class_id == target_class_id
        and det.confidence >= cfg.min_confidence
        and det.bottom_y_ratio >= cfg.zone_bottom_y_ratio_threshold
    )


def to_actuator_command(cmd: ControlCommand, limits: ControlLimitsConfig) -> ControlCommand:
    """Convert a logical command to the vehicle's steering convention.

    Limits are in logical coordinates, so clamping happens before steering_sign is applied.
    Call exactly once per command, right before actuation.
    """
    sanitized = sanitize_and_clamp_command(cmd, limits)
    if sanitized.brake:
        return sanitized
    steering = apply_steering_sign(sanitized.steering, limits)
    return replace(sanitized, steering=0.0 if steering == 0.0 else steering)  # no -0.0
