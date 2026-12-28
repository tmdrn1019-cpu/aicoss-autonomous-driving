"""Hardware-agnostic vehicle safety primitives."""

import math

from autocar_delivery.config import ControlLimitsConfig
from autocar_delivery.types import ControlCommand


def make_stop_command(timestamp_s: float = 0.0, source: str = "failsafe") -> ControlCommand:
    return ControlCommand(
        steering=0.0, throttle=0.0, brake=True, timestamp_s=timestamp_s, source=source
    )


def sanitize_and_clamp_command(cmd: ControlCommand, limits: ControlLimitsConfig) -> ControlCommand:
    """Clamp a command to its limits, or stop if it brakes or is non-finite.

    Does not apply steering_sign; see apply_steering_sign.
    """
    if not (math.isfinite(cmd.steering) and math.isfinite(cmd.throttle)):
        return make_stop_command(cmd.timestamp_s, "failsafe_nonfinite")
    if cmd.brake:
        return make_stop_command(cmd.timestamp_s, cmd.source)
    return ControlCommand(
        steering=min(max(cmd.steering, limits.steering_min), limits.steering_max),
        throttle=min(max(cmd.throttle, limits.throttle_min), limits.throttle_max),
        timestamp_s=cmd.timestamp_s,
        source=cmd.source,
    )


def apply_steering_sign(steering: float, limits: ControlLimitsConfig) -> float:
    """Convert steering to the vehicle's sign convention; apply exactly once per command."""
    return steering * limits.steering_sign


def is_frame_fresh(frame_timestamp_s: float, now_s: float, timeout_s: float) -> bool:
    """Return whether a frame is within timeout_s; future or non-finite times are not fresh."""
    if not all(map(math.isfinite, (frame_timestamp_s, now_s, timeout_s))) or timeout_s <= 0:
        return False
    return 0.0 <= now_s - frame_timestamp_s <= timeout_s
