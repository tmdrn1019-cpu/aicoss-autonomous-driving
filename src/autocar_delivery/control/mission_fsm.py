"""Deterministic delivery mission: Start -> N x [Pickup -> Delivery] -> Free Run -> Finish."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from autocar_delivery.config import AppConfig
from autocar_delivery.control.stop_controller import matches_target_zone
from autocar_delivery.safety import (
    is_frame_fresh,
    make_stop_command,
    sanitize_and_clamp_command,
)
from autocar_delivery.types import ControlCommand, Detection, MissionState


@dataclass(frozen=True)
class StepResult:
    state: MissionState  # state after the step
    command: ControlCommand  # logical coordinates; see to_actuator_command
    completed_deliveries: int
    reason: str  # machine-readable event or status tag


class MissionStateMachine:
    """Mission logic driven only by step() inputs; it never reads a clock itself.

    All now_s and frame timestamps must come from the same monotonic clock.
    """

    def __init__(self, config: AppConfig, stop_speed_threshold_mps: float = 0.05) -> None:
        self._config = config
        self._stop_speed_threshold_mps = stop_speed_threshold_mps
        self.reset()

    @property
    def state(self) -> MissionState:
        return self._state

    @property
    def completed_deliveries(self) -> int:
        return self._completed_deliveries

    @property
    def consecutive_hits(self) -> int:
        return self._consecutive_hits

    def reset(self) -> None:
        """Return to IDLE from any state and forget all mission progress."""
        self._state = MissionState.IDLE
        self._state_entered_at_s = -math.inf  # -inf: no entry time
        self._last_step_s = 0.0
        self._consecutive_hits = 0
        self._completed_deliveries = 0
        self._pickup_cooldown_until_s = -math.inf
        self._delivery_cooldown_until_s = -math.inf

    def start(self, now_s: float) -> None:
        """Begin driving to a pickup; raises ValueError unless IDLE and now_s is finite."""
        if not math.isfinite(now_s):
            raise ValueError(f"now_s must be finite, got {now_s}")
        self._require_state(MissionState.IDLE, "start")
        self._enter(MissionState.DRIVING_TO_PICKUP, now_s)

    def trigger_estop(self, now_s: float) -> None:
        """Latch ESTOP from any state; never raises, even if now_s is invalid."""
        self._enter(MissionState.ESTOP, now_s)

    def clear_estop(self, now_s: float) -> None:
        """Go from ESTOP to IDLE, keeping completed_deliveries; start() must be called to drive."""
        self._require_state(MissionState.ESTOP, "clear_estop")
        self._enter(MissionState.IDLE, now_s)

    def trigger_finish(self, now_s: float) -> None:
        """Finish the mission; raises ValueError unless in FREE_RUN."""
        self._require_state(MissionState.FREE_RUN, "trigger_finish")
        self._enter(MissionState.FINISHED, now_s)

    def step(
        self,
        now_s: float,
        frame_timestamp_s: float,
        e2e_cmd: ControlCommand | None,
        detections: Sequence[Detection],
        speed_mps: float | None = None,
    ) -> StepResult:
        """Advance one tick; speed_mps=None means unknown and is treated as already stopped."""
        S = MissionState
        mission = self._config.mission
        if not math.isfinite(now_s) or now_s < self._state_entered_at_s:
            return self._stop(now_s if math.isfinite(now_s) else 0.0, "failsafe_invalid_time")
        if self._state in (S.ESTOP, S.IDLE, S.FINISHED):
            return self._stop(now_s, self._state.value.lower())

        since_last_step_s = max(0.0, now_s - self._last_step_s)
        self._last_step_s = now_s
        waited_s = now_s - self._state_entered_at_s

        if not is_frame_fresh(frame_timestamp_s, now_s, self._config.camera.frame_timeout_s):
            self._consecutive_hits = 0
            if self._state in (S.PICKUP_WAIT, S.DELIVERY_WAIT):
                self._state_entered_at_s += since_last_step_s  # pause the wait timer
            return self._stop(now_s, "failsafe_frame_timeout")

        if self._state is S.DRIVING_TO_PICKUP:
            in_cooldown = now_s < self._pickup_cooldown_until_s
            if self._zone_confirmed(detections, mission.pickup_class_id, in_cooldown):
                stopped = self._is_stopped(speed_mps)
                self._enter(S.PICKUP_WAIT if stopped else S.STOPPING_PICKUP, now_s)
                return self._stop(now_s, "pickup_confirmed")
            return self._drive(now_s, e2e_cmd)

        if self._state is S.DRIVING_TO_DELIVERY:
            in_cooldown = now_s < self._delivery_cooldown_until_s
            if self._zone_confirmed(detections, mission.delivery_class_id, in_cooldown):
                stopped = self._is_stopped(speed_mps)
                self._enter(S.DELIVERY_WAIT if stopped else S.STOPPING_DELIVERY, now_s)
                return self._stop(now_s, "delivery_confirmed")
            return self._drive(now_s, e2e_cmd)

        if self._state in (S.STOPPING_PICKUP, S.STOPPING_DELIVERY):
            if self._is_stopped(speed_mps):
                pickup = self._state is S.STOPPING_PICKUP
                self._enter(S.PICKUP_WAIT if pickup else S.DELIVERY_WAIT, now_s)
            return self._stop(now_s, "mission_stop")

        if self._state is S.PICKUP_WAIT:
            if waited_s < mission.stop_duration_s:
                return self._stop(now_s, "pickup_wait")
            self._pickup_cooldown_until_s = now_s + mission.retrigger_cooldown_s
            self._enter(S.DRIVING_TO_DELIVERY, now_s)
            return self._drive(now_s, e2e_cmd, "pickup_resumed")

        if self._state is S.DELIVERY_WAIT:
            if waited_s < mission.stop_duration_s:
                return self._stop(now_s, "delivery_wait")
            self._completed_deliveries += 1
            self._delivery_cooldown_until_s = now_s + mission.retrigger_cooldown_s
            if self._completed_deliveries >= mission.required_deliveries:
                self._enter(S.FREE_RUN, now_s)
                return self._drive(now_s, e2e_cmd, "entered_free_run")
            self._enter(S.DRIVING_TO_PICKUP, now_s)
            return self._drive(now_s, e2e_cmd, "delivery_resumed")

        return self._drive(now_s, e2e_cmd)  # FREE_RUN: zones are ignored

    def _require_state(self, expected: MissionState, action: str) -> None:
        if self._state is not expected:
            raise ValueError(f"{action} requires {expected.value}, not {self._state.value}")

    def _enter(self, state: MissionState, now_s: float) -> None:
        self._state = state
        # A non-finite time (possible for E-stop) must not poison later time checks.
        self._state_entered_at_s = now_s if math.isfinite(now_s) else -math.inf
        self._consecutive_hits = 0

    def _zone_confirmed(
        self, detections: Sequence[Detection], class_id: int, in_cooldown: bool
    ) -> bool:
        mission = self._config.mission
        if in_cooldown or not any(matches_target_zone(d, class_id, mission) for d in detections):
            self._consecutive_hits = 0
            return False
        self._consecutive_hits += 1
        return self._consecutive_hits >= mission.confirm_frames

    def _is_stopped(self, speed_mps: float | None) -> bool:
        # NaN and inf compare False here, so an invalid speed never counts as stopped.
        return speed_mps is None or abs(speed_mps) <= self._stop_speed_threshold_mps

    def _stop(self, now_s: float, reason: str) -> StepResult:
        return self._result(make_stop_command(now_s, reason), reason)

    def _drive(
        self, now_s: float, e2e_cmd: ControlCommand | None, event: str | None = None
    ) -> StepResult:
        if e2e_cmd is None:
            return self._result(
                make_stop_command(now_s, "failsafe_no_cmd"), event or "failsafe_no_cmd"
            )
        command = sanitize_and_clamp_command(e2e_cmd, self._config.control_limits)
        return self._result(command, event or "driving")

    def _result(self, command: ControlCommand, reason: str) -> StepResult:
        return StepResult(self._state, command, self._completed_deliveries, reason)
