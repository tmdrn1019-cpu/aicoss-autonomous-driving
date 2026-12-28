import math
from dataclasses import replace
from pathlib import Path

import pytest

from autocar_delivery.config import (
    AppConfig,
    ControlLimitsConfig,
    MissionConfig,
    load_config,
)
from autocar_delivery.control import (
    MissionStateMachine,
    StepResult,
    is_valid_detection,
    matches_target_zone,
    to_actuator_command,
)
from autocar_delivery.types import ControlCommand, Detection, MissionState

NONFINITE = (math.nan, math.inf, -math.inf)

# Fixed values, so Day-1 tuning of configs/default.yaml cannot break these tests.
MISSION = MissionConfig(
    required_deliveries=3,
    pickup_class_id=0,
    pickup_class_name="pickup_zone",
    delivery_class_id=1,
    delivery_class_name="delivery_zone",
    min_confidence=0.5,
    confirm_frames=3,
    stop_duration_s=3.0,
    retrigger_cooldown_s=5.0,
    zone_bottom_y_ratio_threshold=0.75,
)
LIMITS = ControlLimitsConfig(
    steering_min=-0.8, steering_max=0.9, throttle_min=0.0, throttle_max=0.6, steering_sign=1
)
_DEFAULT = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
CONFIG = AppConfig(
    camera=replace(_DEFAULT.camera, frame_timeout_s=0.5),
    e2e_preprocess=_DEFAULT.e2e_preprocess,
    control_limits=LIMITS,
    mission=MISSION,
)

PICKUP = Detection(0, "pickup_zone", 0.9, (10.0, 10.0, 50.0, 90.0), 100, 100)
DELIVERY = Detection(1, "delivery_zone", 0.9, (10.0, 10.0, 50.0, 90.0), 100, 100)

INVALID_CHANGES = [
    {"frame_width": 0},
    {"frame_height": 0},
    {"frame_height": -100},
    *[{"confidence": bad} for bad in NONFINITE],
    *[
        {"bbox_xyxy": tuple(bad if i == j else 90.0 for j in range(4))}
        for bad in NONFINITE
        for i in range(4)
    ],
]


# --- stop_controller ---


def test_finite_detection_is_valid():
    assert is_valid_detection(PICKUP) is True


@pytest.mark.parametrize("changes", INVALID_CHANGES)
def test_malformed_detection_is_invalid_and_never_matches(changes):
    det = replace(PICKUP, **changes)
    assert is_valid_detection(det) is False
    assert matches_target_zone(det, 0, MISSION) is False


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, True),
        ({"confidence": 0.5}, True),
        ({"confidence": 0.49}, False),
        ({"bbox_xyxy": (10.0, 10.0, 50.0, 75.0)}, True),
        ({"bbox_xyxy": (10.0, 10.0, 50.0, 74.0)}, False),
        ({"class_id": 1}, False),
    ],
)
def test_matches_target_zone_thresholds_are_inclusive(changes, expected):
    assert matches_target_zone(replace(PICKUP, **changes), 0, MISSION) is expected


@pytest.mark.parametrize(
    ("sign", "steering", "expected"),
    [
        (1, 0.25, 0.25),
        (1, 5.0, 0.9),
        (1, -5.0, -0.8),
        (-1, 0.25, -0.25),
        (-1, 5.0, -0.9),
        (-1, -5.0, 0.8),
    ],
)
def test_actuator_command_clamps_logically_then_applies_sign_once(sign, steering, expected):
    cmd = ControlCommand(steering, 5.0, timestamp_s=1.5, source="e2e")
    assert to_actuator_command(cmd, replace(LIMITS, steering_sign=sign)) == ControlCommand(
        expected, 0.6, brake=False, timestamp_s=1.5, source="e2e"
    )


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("steering", [0.0, -0.0])
@pytest.mark.parametrize("brake", [False, True])
def test_actuator_command_has_no_negative_zero_steering(sign, steering, brake):
    cmd = ControlCommand(steering, 0.3, brake=brake)
    out = to_actuator_command(cmd, replace(LIMITS, steering_sign=sign))
    assert out.steering == 0.0 and math.copysign(1.0, out.steering) == 1.0


@pytest.mark.parametrize("sign", [1, -1])
def test_actuator_command_preserves_brake(sign):
    cmd = ControlCommand(0.5, 0.5, brake=True, timestamp_s=1.5, source="mission")
    assert to_actuator_command(cmd, replace(LIMITS, steering_sign=sign)) == ControlCommand(
        0.0, 0.0, brake=True, timestamp_s=1.5, source="mission"
    )


@pytest.mark.parametrize("bad", NONFINITE)
@pytest.mark.parametrize("field", ["steering", "throttle"])
def test_actuator_command_stops_on_nonfinite_input(bad, field):
    cmd = ControlCommand(**{"steering": 0.1, "throttle": 0.2, field: bad})
    out = to_actuator_command(cmd, replace(LIMITS, steering_sign=-1))
    assert (out.steering, out.throttle, out.brake) == (0.0, 0.0, True)


# --- mission_fsm ---

S = MissionState
DRIVING_STATES = (S.DRIVING_TO_PICKUP, S.DRIVING_TO_DELIVERY, S.FREE_RUN)
STOPPED_STATES = (S.STOPPING_PICKUP, S.PICKUP_WAIT, S.STOPPING_DELIVERY, S.DELIVERY_WAIT)
ACTIVE_STATES = DRIVING_STATES + STOPPED_STATES

DT = 0.125  # exact in binary, so timer boundaries can be tested with ==
CMD = ControlCommand(0.25, 0.5, timestamp_s=1.0, source="e2e")


def tick(fsm, now_s, *detections, cmd=CMD, speed=None, frame_s=None) -> StepResult:
    return fsm.step(now_s, now_s if frame_s is None else frame_s, cmd, detections, speed)


def run(fsm, start_s, end_s, *detections) -> StepResult:
    """Tick every DT over [start_s, end_s] and return the last result."""
    for i in range(round((end_s - start_s) / DT) + 1):
        result = tick(fsm, start_s + i * DT, *detections)
    return result


def machine_in(target: MissionState) -> tuple[MissionStateMachine, float]:
    """Drive a new machine through its public API; returns it and the time it entered target."""
    fsm, now = MissionStateMachine(CONFIG), 0.0
    if target is S.IDLE:
        return fsm, now
    fsm.start(now)
    if target is S.ESTOP:
        fsm.trigger_estop(now)
        return fsm, now
    while fsm.state is not (S.FREE_RUN if target is S.FINISHED else target):
        now += DT
        assert now < 100.0, f"never reached {target}"
        moving = fsm.state in DRIVING_STATES
        tick(fsm, now, PICKUP, DELIVERY, speed=1.0 if moving else 0.0)
    if target is S.FINISHED:
        fsm.trigger_finish(now)
    return fsm, now


def assert_stopped(result: StepResult, reason: str) -> None:
    cmd = result.command
    assert (cmd.steering, cmd.throttle, cmd.brake) == (0.0, 0.0, True)
    assert result.reason == reason


def test_full_mission():
    fsm = MissionStateMachine(CONFIG)
    assert_stopped(tick(fsm, 0.0, PICKUP), "idle")
    fsm.start(0.0)
    assert (fsm.state, fsm.completed_deliveries) == (S.DRIVING_TO_PICKUP, 0)

    visited, reasons, now = [], [], 0.0
    while fsm.state is not S.FREE_RUN:
        now += DT
        assert now < 100.0
        result = tick(fsm, now, PICKUP, DELIVERY)
        assert (result.state, result.completed_deliveries) == (fsm.state, fsm.completed_deliveries)
        if result.state in STOPPED_STATES:
            assert_stopped(result, result.reason)
        else:
            assert result.command == CMD
        if (step := (result.state, result.completed_deliveries)) not in visited:
            visited.append(step)
        if reasons[-1:] != [result.reason]:
            reasons.append(result.reason)

    assert visited == [
        (S.DRIVING_TO_PICKUP, 0),
        (S.PICKUP_WAIT, 0),
        (S.DRIVING_TO_DELIVERY, 0),
        (S.DELIVERY_WAIT, 0),
        (S.DRIVING_TO_PICKUP, 1),
        (S.PICKUP_WAIT, 1),
        (S.DRIVING_TO_DELIVERY, 1),
        (S.DELIVERY_WAIT, 1),
        (S.DRIVING_TO_PICKUP, 2),
        (S.PICKUP_WAIT, 2),
        (S.DRIVING_TO_DELIVERY, 2),
        (S.DELIVERY_WAIT, 2),
        (S.FREE_RUN, 3),
    ]
    pickup = ["driving", "pickup_confirmed", "pickup_wait", "pickup_resumed"]
    delivery = ["driving", "delivery_confirmed", "delivery_wait"]
    leg = pickup + delivery
    assert reasons == [*leg, "delivery_resumed", *leg, "delivery_resumed", *leg, "entered_free_run"]

    result = run(fsm, now + DT, now + 10.0, PICKUP, DELIVERY)
    assert result == StepResult(S.FREE_RUN, CMD, 3, "driving")
    fsm.trigger_finish(now + 10.0)
    result = tick(fsm, now + 10.0 + DT)
    assert_stopped(result, "finished")
    assert (result.state, result.completed_deliveries) == (S.FINISHED, 3)


@pytest.mark.parametrize(
    ("stopping", "waiting", "resumed"),
    [
        (S.STOPPING_PICKUP, S.PICKUP_WAIT, S.DRIVING_TO_DELIVERY),
        (S.STOPPING_DELIVERY, S.DELIVERY_WAIT, S.DRIVING_TO_PICKUP),
    ],
)
def test_wait_timer_starts_only_once_vehicle_has_stopped(stopping, waiting, resumed):
    fsm, now = machine_in(stopping)
    # Far longer than stop_duration_s; reverse motion and invalid speeds are not "stopped".
    for speed in [0.5] * 40 + [0.051, -0.5, *NONFINITE]:
        now += DT
        result = tick(fsm, now, speed=speed)
        assert_stopped(result, "mission_stop")
        assert result.state is stopping

    stopped_s = now + DT
    result = tick(fsm, stopped_s, speed=0.05)
    assert_stopped(result, "mission_stop")
    assert result.state is waiting
    assert run(fsm, stopped_s + DT, stopped_s + 3.0 - DT).state is waiting
    assert tick(fsm, stopped_s + 3.0).state is resumed


@pytest.mark.parametrize("stopping", [S.STOPPING_PICKUP, S.STOPPING_DELIVERY])
def test_unknown_speed_counts_as_stopped(stopping):
    fsm, now = machine_in(stopping)
    assert tick(fsm, now + DT, speed=None).state in (S.PICKUP_WAIT, S.DELIVERY_WAIT)


@pytest.mark.parametrize(
    ("driving", "zone", "waiting"),
    [
        (S.DRIVING_TO_PICKUP, PICKUP, S.PICKUP_WAIT),
        (S.DRIVING_TO_DELIVERY, DELIVERY, S.DELIVERY_WAIT),
    ],
)
def test_debounce_requires_consecutive_frames(driving, zone, waiting):
    fsm, now = machine_in(driving)
    seen = [(zone,), (zone,), (), (zone,), (zone,)]
    for i, (detections, hits) in enumerate(zip(seen, [1, 2, 0, 1, 2]), start=1):
        result = tick(fsm, now + i * DT, *detections)
        assert (result.state, result.reason, fsm.consecutive_hits) == (driving, "driving", hits)
    # Any one match among other detections counts.
    result = tick(fsm, now + 6 * DT, replace(zone, confidence=0.1), zone)
    assert_stopped(result, f"{zone.class_name.removesuffix('_zone')}_confirmed")
    assert (result.state, fsm.consecutive_hits) == (waiting, 0)


@pytest.mark.parametrize("driving", DRIVING_STATES)
@pytest.mark.parametrize(
    "changes",
    [{"confidence": 0.49}, {"bbox_xyxy": (10.0, 10.0, 50.0, 74.0)}, *INVALID_CHANGES],
)
def test_false_positives_never_stop_the_vehicle(driving, changes):
    fsm, now = machine_in(driving)
    result = run(
        fsm, now + DT, now + 6 * DT, replace(PICKUP, **changes), replace(DELIVERY, **changes)
    )
    assert (result.state, result.command, fsm.consecutive_hits) == (driving, CMD, 0)


@pytest.mark.parametrize(
    ("driving", "wrong_zones"),
    [
        (S.DRIVING_TO_PICKUP, [DELIVERY]),
        (S.DRIVING_TO_DELIVERY, [PICKUP]),
        (S.FREE_RUN, [PICKUP, DELIVERY]),
    ],
)
def test_wrong_phase_zones_are_ignored(driving, wrong_zones):
    fsm, now = machine_in(driving)
    result = run(fsm, now + DT, now + 20.0, *wrong_zones)
    assert (result.state, result.command, fsm.consecutive_hits) == (driving, CMD, 0)


def test_pickup_zone_is_ignored_until_cooldown_expires():
    fsm, resumed_s = machine_in(S.DRIVING_TO_DELIVERY)
    # Fastest possible delivery, back to looking for a pickup at +3.375 s.
    assert run(fsm, resumed_s + DT, resumed_s + 3.375, DELIVERY).state is S.DRIVING_TO_PICKUP
    result = run(fsm, resumed_s + 3.5, resumed_s + 4.875, PICKUP)
    assert (result.state, fsm.consecutive_hits) == (S.DRIVING_TO_PICKUP, 0)
    tick(fsm, resumed_s + 5.0, PICKUP)
    assert fsm.consecutive_hits == 1
    assert run(fsm, resumed_s + 5.125, resumed_s + 5.25, PICKUP).state is S.PICKUP_WAIT


def test_delivery_zone_is_ignored_until_cooldown_expires():
    fsm, now = machine_in(S.DRIVING_TO_DELIVERY)
    run(fsm, now + DT, now + 2.0)  # a longer leg, so the pickup cooldown is over by the resume
    resumed_s = now + 2.0 + 3.375
    assert run(fsm, now + 2.0 + DT, resumed_s, DELIVERY).state is S.DRIVING_TO_PICKUP
    result = run(fsm, resumed_s + DT, resumed_s + 3.375, PICKUP)
    assert result.state is S.DRIVING_TO_DELIVERY
    result = run(fsm, resumed_s + 3.5, resumed_s + 4.875, DELIVERY)
    assert (result.state, fsm.consecutive_hits) == (S.DRIVING_TO_DELIVERY, 0)
    tick(fsm, resumed_s + 5.0, DELIVERY)
    assert fsm.consecutive_hits == 1
    assert run(fsm, resumed_s + 5.125, resumed_s + 5.25, DELIVERY).state is S.DELIVERY_WAIT


@pytest.mark.parametrize("state", ACTIVE_STATES)
@pytest.mark.parametrize("frame_age_s", [0.625, -DT, *NONFINITE])
def test_stale_or_future_frame_stops_without_transition(state, frame_age_s):
    fsm, now = machine_in(state)
    completed = fsm.completed_deliveries
    for i in range(1, 60):  # well past stop_duration_s
        t = now + i * DT
        result = tick(fsm, t, PICKUP, DELIVERY, speed=0.0, frame_s=t - frame_age_s)
        assert_stopped(result, "failsafe_frame_timeout")
        assert (result.state, result.completed_deliveries) == (state, completed)


def test_stale_frame_resets_debounce():
    fsm, now = machine_in(S.DRIVING_TO_PICKUP)
    run(fsm, now + DT, now + 2 * DT, PICKUP)
    tick(fsm, now + 3 * DT, PICKUP, frame_s=now - 1.0)
    assert fsm.consecutive_hits == 0
    assert run(fsm, now + 4 * DT, now + 5 * DT, PICKUP).state is S.DRIVING_TO_PICKUP


@pytest.mark.parametrize("waiting", [S.PICKUP_WAIT, S.DELIVERY_WAIT])
def test_stale_frames_pause_the_wait_timer(waiting):
    fsm, now = machine_in(waiting)
    tick(fsm, now + 1.0)  # 1 s waited
    tick(fsm, now + 2.0, frame_s=now)  # stale: not counted
    tick(fsm, now + 4.0, frame_s=now)  # stale: not counted
    assert tick(fsm, now + 5.0).state is waiting  # 2 s waited
    assert tick(fsm, now + 6.0 - DT).state is waiting
    assert tick(fsm, now + 6.0).state is not waiting  # 3 s waited


@pytest.mark.parametrize("driving", DRIVING_STATES)
def test_missing_e2e_command_stops(driving):
    fsm, now = machine_in(driving)
    result = tick(fsm, now + DT, cmd=None)
    assert_stopped(result, "failsafe_no_cmd")
    assert result.state is driving
    assert tick(fsm, now + 2 * DT).command == CMD


@pytest.mark.parametrize("driving", DRIVING_STATES)
@pytest.mark.parametrize("bad", NONFINITE)
@pytest.mark.parametrize("field", ["steering", "throttle"])
def test_nonfinite_e2e_command_stops(driving, bad, field):
    fsm, now = machine_in(driving)
    result = tick(fsm, now + DT, cmd=replace(CMD, **{field: bad}))
    assert_stopped(result, "driving")
    assert result.command.source == "failsafe_nonfinite"


@pytest.mark.parametrize(
    ("waiting", "resumed", "reason"),
    [
        (S.PICKUP_WAIT, S.DRIVING_TO_DELIVERY, "pickup_resumed"),
        (S.DELIVERY_WAIT, S.DRIVING_TO_PICKUP, "delivery_resumed"),
    ],
)
@pytest.mark.parametrize("cmd", [None, replace(CMD, throttle=math.nan)])
def test_resume_without_a_usable_command_stays_stopped(waiting, resumed, reason, cmd):
    fsm, now = machine_in(waiting)
    result = tick(fsm, now + 3.0, cmd=cmd)
    assert_stopped(result, reason)
    assert result.state is resumed


@pytest.mark.parametrize("state", list(S))
@pytest.mark.parametrize("bad_now", [*NONFINITE, "backwards"])
def test_invalid_time_stops_without_changing_progress(state, bad_now):
    fsm, now = machine_in(state)
    if state is S.IDLE:
        fsm.start(now)
        fsm.trigger_estop(now)
        fsm.clear_estop(now)
    if state in (S.DRIVING_TO_PICKUP, S.DRIVING_TO_DELIVERY):
        tick(fsm, now + DT, PICKUP, DELIVERY)
    before = (fsm.state, fsm.completed_deliveries, fsm.consecutive_hits)
    result = tick(
        fsm, now - DT if bad_now == "backwards" else bad_now, PICKUP, DELIVERY, frame_s=now
    )
    assert_stopped(result, "failsafe_invalid_time")
    assert math.isfinite(result.command.timestamp_s)
    assert (fsm.state, fsm.completed_deliveries, fsm.consecutive_hits) == before


def test_commands_are_clamped_but_stay_in_logical_coordinates():
    fsm = MissionStateMachine(replace(CONFIG, control_limits=replace(LIMITS, steering_sign=-1)))
    fsm.start(0.0)
    result = tick(fsm, DT, cmd=ControlCommand(5.0, 5.0))
    assert (result.command.steering, result.command.throttle) == (0.9, 0.6)


@pytest.mark.parametrize("state", list(S))
@pytest.mark.parametrize("bad_time", [None, *NONFINITE])
def test_estop_latches_from_any_state(state, bad_time):
    fsm, now = machine_in(state)
    if state in (S.DRIVING_TO_PICKUP, S.DRIVING_TO_DELIVERY):
        now += DT
        tick(fsm, now, PICKUP, DELIVERY)
    # A broken clock must not be able to block or disturb an emergency stop.
    fsm.trigger_estop(now if bad_time is None else bad_time)
    assert (fsm.state, fsm.consecutive_hits) == (S.ESTOP, 0)
    for i in range(1, 80):
        result = tick(fsm, now + i * DT, PICKUP, DELIVERY, speed=0.0)
        assert_stopped(result, "estop")
        assert result.state is S.ESTOP


def test_clearing_estop_needs_an_explicit_restart():
    fsm, now = machine_in(S.ESTOP)
    with pytest.raises(ValueError):
        fsm.start(now)
    assert fsm.state is S.ESTOP
    fsm.clear_estop(now)
    result = run(fsm, now + DT, now + 10.0)
    assert_stopped(result, "idle")
    assert result.state is S.IDLE
    fsm.start(now + 10.0)
    assert tick(fsm, now + 10.0 + DT).command == CMD


def test_estop_keeps_completed_deliveries_until_reset():
    fsm, now = machine_in(S.FREE_RUN)
    fsm.trigger_estop(now)
    fsm.clear_estop(now)
    assert fsm.completed_deliveries == 3
    fsm.reset()
    assert fsm.completed_deliveries == 0


@pytest.mark.parametrize("state", [s for s in S if s is not S.ESTOP])
def test_clear_estop_is_rejected_outside_estop(state):
    fsm, now = machine_in(state)
    with pytest.raises(ValueError):
        fsm.clear_estop(now)
    assert fsm.state is state


@pytest.mark.parametrize("state", [s for s in S if s is not S.IDLE])
def test_start_is_rejected_unless_idle(state):
    fsm, now = machine_in(state)
    with pytest.raises(ValueError):
        fsm.start(now)
    assert fsm.state is state


@pytest.mark.parametrize("bad", NONFINITE)
def test_start_rejects_nonfinite_time(bad):
    fsm = MissionStateMachine(CONFIG)
    with pytest.raises(ValueError):
        fsm.start(bad)
    assert fsm.state is S.IDLE


@pytest.mark.parametrize("state", [s for s in S if s is not S.FREE_RUN])
def test_finish_is_rejected_before_free_run(state):
    fsm, now = machine_in(state)
    with pytest.raises(ValueError):
        fsm.trigger_finish(now)
    assert fsm.state is state


@pytest.mark.parametrize("state", list(S))
def test_reset_returns_to_a_fresh_idle_machine(state):
    fsm, now = machine_in(state)
    if state in (S.DRIVING_TO_PICKUP, S.DRIVING_TO_DELIVERY):
        now += DT
        tick(fsm, now, PICKUP, DELIVERY)
    fsm.reset()
    assert (fsm.state, fsm.completed_deliveries, fsm.consecutive_hits) == (S.IDLE, 0, 0)
    assert_stopped(tick(fsm, 0.0), "idle")  # a restarted clock is accepted
    # Cooldowns from the previous run are gone: the first pickup triggers at once.
    fsm.start(now)
    assert run(fsm, now + DT, now + 3 * DT, PICKUP).state is S.PICKUP_WAIT
