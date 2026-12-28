"""Hardware-agnostic driving pipeline: E2E driving + zone detection + mission state machine."""

import logging
import math
import time
from dataclasses import dataclass, replace
from typing import Protocol

from autocar_delivery.config import AppConfig
from autocar_delivery.control import MissionStateMachine, to_actuator_command
from autocar_delivery.detect import ZoneDetector
from autocar_delivery.safety import (
    is_frame_fresh,
    make_stop_command,
    sanitize_and_clamp_command,
)
from autocar_delivery.types import ControlCommand, Detection, Frame, MissionState

logger = logging.getLogger(__name__)

_INACTIVE_STATES = (MissionState.IDLE, MissionState.ESTOP, MissionState.FINISHED)
_ZONE_STATES = (MissionState.DRIVING_TO_PICKUP, MissionState.DRIVING_TO_DELIVERY)
_STOPPING_STATES = (MissionState.STOPPING_PICKUP, MissionState.STOPPING_DELIVERY)


class E2EPredictor(Protocol):
    def predict(self, frame: Frame) -> ControlCommand: ...


@dataclass(frozen=True)
class PipelineTickResult:
    frame_id: int | None
    timestamp_s: float  # now_s of the tick
    state: MissionState  # state after the tick
    completed_deliveries: int
    reason: str  # machine-readable event or status tag
    logical_command: ControlCommand  # before steering_sign
    actuator_command: ControlCommand  # send this one to the vehicle, unchanged
    detections: tuple[Detection, ...]
    e2e_latency_ms: float  # 0.0 when the stage did not run
    detect_latency_ms: float
    total_latency_ms: float
    error: str | None = None


def _elapsed_ms(started_at: float) -> float:
    return (time.perf_counter() - started_at) * 1000.0


def _log_error(stage: str, exc: Exception) -> str:
    error = f"{stage}: {type(exc).__name__}: {exc}"
    logger.error(error)
    return error


class AutonomousDeliveryPipeline:
    """Turns each camera frame into one safe actuator command.

    All now_s and frame timestamps must come from the same monotonic clock. Call
    process_frame() on every control tick, with frame=None when the camera has none.
    stop_speed_threshold_mps applies only when no fsm is given.
    """

    def __init__(
        self,
        app_cfg: AppConfig,
        e2e_predictor: E2EPredictor,
        zone_detector: ZoneDetector,
        fsm: MissionStateMachine | None = None,
        stop_speed_threshold_mps: float = 0.05,
    ) -> None:
        self._cfg = app_cfg
        self._e2e_predictor = e2e_predictor
        self._zone_detector = zone_detector
        self._fsm = fsm or MissionStateMachine(app_cfg, stop_speed_threshold_mps)
        self._forget_last_frame()

    @property
    def state(self) -> MissionState:
        return self._fsm.state

    @property
    def completed_deliveries(self) -> int:
        return self._fsm.completed_deliveries

    @property
    def fsm(self) -> MissionStateMachine:
        return self._fsm

    def start(self, now_s: float) -> None:
        self._fsm.start(now_s)
        self._forget_last_frame()

    def trigger_estop(self, now_s: float) -> None:
        self._fsm.trigger_estop(now_s)

    def clear_estop(self, now_s: float) -> None:
        self._fsm.clear_estop(now_s)

    def trigger_finish(self, now_s: float) -> None:
        self._fsm.trigger_finish(now_s)

    def reset(self) -> None:
        self._fsm.reset()
        self._forget_last_frame()

    def process_frame(
        self, frame: Frame | None, now_s: float, speed_mps: float | None = None
    ) -> PipelineTickResult:
        """Run one control tick; inference failures become a braking stop, never an exception.

        To save on-device compute, the detector runs only while driving to a zone, and the E2E
        model runs in every active state except STOPPING_*.
        """
        started_at = time.perf_counter()
        state = self.state
        if (
            frame is None
            or state in _INACTIVE_STATES
            or not is_frame_fresh(frame.timestamp_s, now_s, self._cfg.camera.frame_timeout_s)
        ):
            # The state machine always stops here; it also handles a non-finite now_s.
            frame_timestamp_s = -math.inf if frame is None else frame.timestamp_s
            step = self._fsm.step(now_s, frame_timestamp_s, None, (), speed_mps)
            return self._result(frame, now_s, started_at, step.command, step.reason)

        if self._last_frame_id is not None and (
            frame.frame_id == self._last_frame_id
            or frame.timestamp_s == self._last_frame_timestamp_s
        ):
            if state in _ZONE_STATES:
                # No step: it would count the same detection twice or reset the count.
                command = replace(self._last_command, timestamp_s=now_s)
                return self._result(frame, now_s, started_at, command, "duplicate_frame_hold")
            step = self._fsm.step(now_s, frame.timestamp_s, self._last_e2e_cmd, (), speed_mps)
            return self._result(frame, now_s, started_at, step.command, step.reason)

        self._last_frame_id = frame.frame_id
        self._last_frame_timestamp_s = frame.timestamp_s
        self._last_e2e_cmd = None
        detections: tuple[Detection, ...] = ()
        detect_ms = e2e_ms = 0.0
        error = None

        if state in _ZONE_STATES:
            stage_started_at = time.perf_counter()
            try:
                detections = tuple(self._zone_detector.detect(frame))
            except Exception as exc:
                # Without a detector the vehicle could drive past a zone, so stop here.
                reason = "failsafe_detect_error"
                return self._result(
                    frame,
                    now_s,
                    started_at,
                    make_stop_command(now_s, reason),
                    reason,
                    detect_ms=_elapsed_ms(stage_started_at),
                    error=_log_error("detect", exc),
                )
            detect_ms = _elapsed_ms(stage_started_at)

        if state not in _STOPPING_STATES:
            stage_started_at = time.perf_counter()
            try:
                # Sanitizing inside the try also catches output that is not a valid command.
                self._last_e2e_cmd = sanitize_and_clamp_command(
                    self._e2e_predictor.predict(frame), self._cfg.control_limits
                )
            except Exception as exc:
                error = _log_error("e2e", exc)
            e2e_ms = _elapsed_ms(stage_started_at)

        step = self._fsm.step(now_s, frame.timestamp_s, self._last_e2e_cmd, detections, speed_mps)
        command, reason = step.command, step.reason
        if error is not None and command.source == "failsafe_no_cmd":
            command = make_stop_command(now_s, "failsafe_e2e_error")
            if reason == "failsafe_no_cmd":  # keep mission events such as "pickup_resumed"
                reason = "failsafe_e2e_error"
        return self._result(
            frame, now_s, started_at, command, reason, detections, e2e_ms, detect_ms, error
        )

    def _forget_last_frame(self) -> None:
        self._last_frame_id: int | None = None
        self._last_frame_timestamp_s = -math.inf
        self._last_e2e_cmd: ControlCommand | None = None  # from the last frame, if it had one
        self._last_command = make_stop_command()  # logical command of the last tick

    def _result(
        self,
        frame: Frame | None,
        now_s: float,
        started_at: float,
        command: ControlCommand,
        reason: str,
        detections: tuple[Detection, ...] = (),
        e2e_ms: float = 0.0,
        detect_ms: float = 0.0,
        error: str | None = None,
    ) -> PipelineTickResult:
        # Every tick is remembered, stops included, so a duplicate frame never revives driving.
        self._last_command = command
        return PipelineTickResult(
            frame_id=None if frame is None else frame.frame_id,
            timestamp_s=now_s,
            state=self.state,
            completed_deliveries=self.completed_deliveries,
            reason=reason,
            logical_command=command,
            # The only place steering_sign is applied.
            actuator_command=to_actuator_command(command, self._cfg.control_limits),
            detections=detections,
            e2e_latency_ms=e2e_ms,
            detect_latency_ms=detect_ms,
            total_latency_ms=_elapsed_ms(started_at),
            error=error,
        )
