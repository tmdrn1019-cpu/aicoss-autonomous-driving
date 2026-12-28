import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from autocar_delivery.config import AppConfig, ControlLimitsConfig, MissionConfig, load_config
from autocar_delivery.control import MissionStateMachine
from autocar_delivery.detect import StubZoneDetector
from autocar_delivery.integration import (
    AutonomousDeliveryPipeline,
    StateTransition,
    render_debug_frame,
    replay_manifest,
    replay_video,
)
from autocar_delivery.integration.replay import main
from autocar_delivery.types import ControlCommand, Detection, Frame, MissionState

REPO = Path(__file__).parents[1]
S = MissionState
DT = 0.125  # exact in binary, so timer comparisons have no rounding error

# Fixed values, so Day-1 tuning of configs/default.yaml cannot break these tests.
MISSION = MissionConfig(
    required_deliveries=3,
    pickup_class_id=0,
    pickup_class_name="pickup_zone",
    delivery_class_id=1,
    delivery_class_name="delivery_zone",
    min_confidence=0.5,
    confirm_frames=3,
    stop_duration_s=1.0,
    retrigger_cooldown_s=2.0,
    zone_bottom_y_ratio_threshold=0.75,
)
_DEFAULT = load_config(REPO / "configs" / "default.yaml")
CONFIG = AppConfig(
    camera=replace(
        _DEFAULT.camera, width=64, height=48, fps=8, color_order="BGR", frame_timeout_s=0.5
    ),
    e2e_preprocess=_DEFAULT.e2e_preprocess,
    control_limits=ControlLimitsConfig(
        steering_min=-0.8, steering_max=0.9, throttle_min=0.0, throttle_max=0.6, steering_sign=1
    ),
    mission=MISSION,
)
# Every tick is one event: confirm on one frame, resume one frame later, one delivery.
QUICK = replace(
    MISSION, required_deliveries=1, confirm_frames=1, stop_duration_s=DT, retrigger_cooldown_s=DT
)

PICKUP = Detection(0, "pickup_zone", 0.9, (10.0, 10.0, 50.0, 45.0), 64, 48)
DELIVERY = Detection(1, "delivery_zone", 0.8, (10.0, 10.0, 50.0, 45.0), 64, 48)
DRIVE = ControlCommand(0.3, 0.4, source="fake")


class FakePredictor:
    """Returns (or raises) `output`, optionally slowly, and records which frames it saw."""

    def __init__(self, output=DRIVE, sleep_s=0.0):
        self.output, self.sleep_s, self.frame_ids = output, sleep_s, []

    def predict(self, frame):
        self.frame_ids.append(frame.frame_id)
        time.sleep(self.sleep_s)
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


class FakeDetector(FakePredictor):
    def __init__(self, output=(), sleep_s=0.0):
        super().__init__(output, sleep_s)

    detect = FakePredictor.predict


def make_frame(index: int, timestamp_s: float | None = None) -> Frame:
    image = np.full((48, 64, 3), 100, dtype=np.uint8)
    return Frame(image, index * DT if timestamp_s is None else timestamp_s, index)


def make_pipeline(predictor=None, detector=None, mission=MISSION, steering_sign=1):
    limits = replace(CONFIG.control_limits, steering_sign=steering_sign)
    config = replace(CONFIG, mission=mission, control_limits=limits)
    return AutonomousDeliveryPipeline(
        config, predictor or FakePredictor(), detector or FakeDetector()
    )


def started(*args, **kwargs):
    pipeline = make_pipeline(*args, **kwargs)
    pipeline.start(0.0)
    return pipeline


def run(pipeline, *indexes, speed_mps=None):
    """Feed fresh frames by index and return the last tick."""
    for index in indexes:
        tick = pipeline.process_frame(make_frame(index), index * DT, speed_mps)
    return tick


def assert_stopped(tick, reason):
    assert tick.reason == reason
    for command in (tick.logical_command, tick.actuator_command):
        assert (command.steering, command.throttle, command.brake) == (0.0, 0.0, True)


# --- pipeline: mission ---


def test_full_mission_reaches_finished():
    # Both zones stay visible, so only the state machine decides which one counts.
    pipeline = make_pipeline(detector=StubZoneDetector(default_detections=(PICKUP, DELIVERY)))
    assert_stopped(pipeline.process_frame(make_frame(0), 0.0), "idle")

    pipeline.start(0.0)
    states = [pipeline.state]
    index = 0
    while pipeline.state is not S.FREE_RUN and index < 200:
        index += 1
        tick = run(pipeline, index)
        assert tick.state is pipeline.state
        assert tick.completed_deliveries == pipeline.completed_deliveries
        assert tick.logical_command.brake is (tick.state in (S.PICKUP_WAIT, S.DELIVERY_WAIT))
        if tick.state is not states[-1]:
            states.append(tick.state)
    assert states == [
        *[S.DRIVING_TO_PICKUP, S.PICKUP_WAIT, S.DRIVING_TO_DELIVERY, S.DELIVERY_WAIT] * 3,
        S.FREE_RUN,
    ]
    assert pipeline.completed_deliveries == 3

    pipeline.trigger_finish(index * DT)
    assert pipeline.state is S.FINISHED
    assert_stopped(run(pipeline, index + 1), "finished")


def test_moving_vehicle_passes_through_stopping_without_inference():
    predictor, detector = FakePredictor(), FakeDetector((PICKUP,))
    pipeline = started(predictor, detector, QUICK)
    assert run(pipeline, 0, speed_mps=0.5).state is S.STOPPING_PICKUP
    assert_stopped(run(pipeline, 1, speed_mps=0.5), "mission_stop")
    assert run(pipeline, 2, speed_mps=0.0).state is S.PICKUP_WAIT
    assert predictor.frame_ids == detector.frame_ids == [0]


def test_stop_speed_threshold_reaches_the_default_state_machine():
    pipeline = AutonomousDeliveryPipeline(
        replace(CONFIG, mission=QUICK),
        FakePredictor(),
        FakeDetector((PICKUP,)),
        stop_speed_threshold_mps=0.6,
    )
    pipeline.start(0.0)
    assert run(pipeline, 0, speed_mps=0.5).state is S.PICKUP_WAIT


def test_uses_the_injected_state_machine():
    fsm = MissionStateMachine(CONFIG)
    pipeline = AutonomousDeliveryPipeline(CONFIG, FakePredictor(), FakeDetector(), fsm)
    pipeline.start(0.0)
    assert pipeline.fsm is fsm
    assert fsm.state is S.DRIVING_TO_PICKUP


def test_free_run_ignores_zones_and_skips_the_detector():
    detector = FakeDetector((PICKUP, DELIVERY))
    pipeline = started(detector=detector, mission=QUICK)
    assert run(pipeline, 0, 1, 2, 3).state is S.FREE_RUN
    detector.frame_ids.clear()
    tick = run(pipeline, 4, 5, 6)
    assert (tick.state, tick.reason, tick.logical_command) == (S.FREE_RUN, "driving", DRIVE)
    assert (detector.frame_ids, tick.detections, tick.detect_latency_ms) == ([], (), 0.0)


@pytest.mark.parametrize("steering_sign", [1, -1])
def test_steering_sign_is_applied_once_to_the_actuator_command_only(steering_sign):
    pipeline = started(steering_sign=steering_sign)
    held = pipeline.process_frame(make_frame(0), 0.0), pipeline.process_frame(make_frame(0), DT)
    for tick in held:
        assert tick.logical_command.steering == 0.3
        assert tick.actuator_command.steering == 0.3 * steering_sign
        assert tick.actuator_command.throttle == 0.4


def test_commands_are_clamped_to_the_limits():
    tick = run(started(FakePredictor(ControlCommand(-5.0, 5.0))), 0)
    assert (tick.actuator_command.steering, tick.actuator_command.throttle) == (-0.8, 0.6)


def test_tick_reports_detections_and_stage_latencies():
    pipeline = started(FakePredictor(sleep_s=0.02), FakeDetector([PICKUP], sleep_s=0.04))
    tick = run(pipeline, 0)
    assert (tick.frame_id, tick.timestamp_s, tick.error) == (0, 0.0, None)
    assert tick.detections == (PICKUP,)
    assert 10 < tick.e2e_latency_ms < tick.detect_latency_ms
    assert tick.total_latency_ms >= tick.e2e_latency_ms + tick.detect_latency_ms


# --- pipeline: missing, invalid and duplicate frames ---


def test_missing_frame_stops_and_resets_confirmation():
    predictor, detector = FakePredictor(), FakeDetector((PICKUP,))
    pipeline = started(predictor, detector)
    run(pipeline, 0, 1)
    tick = pipeline.process_frame(None, 2 * DT)
    assert_stopped(tick, "failsafe_frame_timeout")
    assert (tick.frame_id, tick.state) == (None, S.DRIVING_TO_PICKUP)
    assert pipeline.fsm.consecutive_hits == 0
    assert predictor.frame_ids == detector.frame_ids == [0, 1]


def test_stale_new_frame_stops_without_inference():
    predictor, detector = FakePredictor(), FakeDetector()
    tick = started(predictor, detector).process_frame(make_frame(0), 0.625)
    assert_stopped(tick, "failsafe_frame_timeout")
    assert predictor.frame_ids == detector.frame_ids == []


@pytest.mark.parametrize("now_s", [math.nan, math.inf, -math.inf])
def test_invalid_time_stops_without_inference(now_s):
    predictor = FakePredictor()
    assert_stopped(
        started(predictor).process_frame(make_frame(0), now_s), "failsafe_invalid_time"
    )
    assert predictor.frame_ids == []


def test_estop_stops_without_inference_until_restarted():
    predictor = FakePredictor()
    pipeline = started(predictor)
    run(pipeline, 0)
    pipeline.trigger_estop(DT)
    assert_stopped(run(pipeline, 1), "estop")
    pipeline.clear_estop(2 * DT)
    assert_stopped(run(pipeline, 2), "idle")
    assert predictor.frame_ids == [0]


@pytest.mark.parametrize(
    "duplicate",
    [make_frame(0), make_frame(9, timestamp_s=0.0), make_frame(0, timestamp_s=DT)],
    ids=["same_frame", "same_timestamp", "same_frame_id"],
)
def test_fresh_duplicate_holds_command_and_confirmation_count(duplicate):
    predictor, detector = FakePredictor(), FakeDetector((PICKUP,))
    pipeline = started(predictor, detector)
    run(pipeline, 0)
    for now_s in (0.125, 0.25, 0.375, 0.5):  # more ticks than confirm_frames
        tick = pipeline.process_frame(duplicate, now_s)
        assert (tick.reason, tick.state) == ("duplicate_frame_hold", S.DRIVING_TO_PICKUP)
        assert tick.logical_command == replace(DRIVE, timestamp_s=now_s)
        assert (tick.detections, tick.e2e_latency_ms, tick.detect_latency_ms) == ((), 0.0, 0.0)
    assert predictor.frame_ids == detector.frame_ids == [0]
    # The hold neither added to nor reset the count: two more real frames confirm.
    assert run(pipeline, 5).reason == "driving"
    assert run(pipeline, 6).reason == "pickup_confirmed"


def test_frozen_camera_times_out_and_resets_confirmation():
    pipeline = started(detector=FakeDetector((PICKUP,)))
    run(pipeline, 0, 1)
    assert pipeline.process_frame(make_frame(1), DT + 0.5).reason == "duplicate_frame_hold"
    assert_stopped(pipeline.process_frame(make_frame(1), DT + 0.625), "failsafe_frame_timeout")
    assert pipeline.fsm.consecutive_hits == 0


def test_duplicate_during_wait_advances_the_timer_and_resumes():
    predictor, detector = FakePredictor(), FakeDetector((PICKUP, DELIVERY))
    pipeline = started(predictor, detector, replace(QUICK, stop_duration_s=0.375))
    assert run(pipeline, 0, 1).state is S.PICKUP_WAIT
    assert_stopped(pipeline.process_frame(make_frame(1), 0.25), "pickup_wait")
    tick = pipeline.process_frame(make_frame(1), 0.375)
    assert (tick.reason, tick.logical_command) == ("pickup_resumed", DRIVE)
    assert (predictor.frame_ids, detector.frame_ids) == ([0, 1], [0])


def test_duplicate_in_free_run_reuses_the_command_only_if_that_frame_had_one():
    predictor = FakePredictor()
    pipeline = started(predictor, FakeDetector((PICKUP, DELIVERY)), QUICK)
    run(pipeline, 0, 1, 2, 3, 4)
    assert pipeline.process_frame(make_frame(4), 5 * DT).logical_command == DRIVE
    predictor.output = RuntimeError("boom")
    assert_stopped(run(pipeline, 6), "failsafe_e2e_error")
    assert_stopped(pipeline.process_frame(make_frame(6), 7 * DT), "failsafe_no_cmd")


@pytest.mark.parametrize("restart", ["reset", "estop"])
def test_restart_forgets_the_last_frame(restart):
    predictor = FakePredictor()
    pipeline = started(predictor)
    run(pipeline, 0)
    if restart == "reset":
        pipeline.reset()
        assert pipeline.state is S.IDLE
    else:
        pipeline.trigger_estop(0.0)
        pipeline.clear_estop(0.0)
    pipeline.start(0.0)
    assert pipeline.process_frame(make_frame(0), DT).reason == "driving"
    assert predictor.frame_ids == [0, 0]


# --- pipeline: inference failures ---


def test_e2e_exception_stops_and_reports_the_error():
    tick = run(started(FakePredictor(RuntimeError("boom"))), 0)
    assert_stopped(tick, "failsafe_e2e_error")
    assert tick.logical_command.source == "failsafe_e2e_error"
    assert tick.error == "e2e: RuntimeError: boom"


@pytest.mark.parametrize("output", [None, (0.1, 0.2), ControlCommand(None, 0.2)])
def test_malformed_e2e_output_is_an_e2e_error(output):
    tick = run(started(FakePredictor(output)), 0)
    assert_stopped(tick, "failsafe_e2e_error")
    assert tick.error.startswith("e2e: ")


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_nonfinite_e2e_output_stops(bad):
    tick = run(started(FakePredictor(ControlCommand(bad, 0.2))), 0)
    assert tick.actuator_command.brake is True
    assert tick.logical_command.source == "failsafe_nonfinite"


def test_e2e_exception_does_not_hide_mission_events():
    pipeline = started(FakePredictor(RuntimeError("boom")), FakeDetector((PICKUP,)), QUICK)
    confirmed = run(pipeline, 0)
    assert_stopped(confirmed, "pickup_confirmed")
    resumed = run(pipeline, 1)
    assert_stopped(resumed, "pickup_resumed")
    assert resumed.state is S.DRIVING_TO_DELIVERY
    assert confirmed.error == resumed.error == "e2e: RuntimeError: boom"


@pytest.mark.parametrize(
    ("output", "error"),
    [(ValueError("bad blob"), "detect: ValueError: bad blob"), (None, "detect: TypeError: ")],
)
def test_detector_failure_stops_without_mission_progress(output, error):
    predictor, detector = FakePredictor(), FakeDetector((PICKUP,))
    pipeline = started(predictor, detector)
    run(pipeline, 0)
    detector.output = output
    tick = run(pipeline, 1)
    assert_stopped(tick, "failsafe_detect_error")
    assert tick.error.startswith(error)
    assert (tick.state, tick.completed_deliveries) == (S.DRIVING_TO_PICKUP, 0)
    # Repeating the failed frame must hold the stop, not the command from the frame before it.
    assert_stopped(pipeline.process_frame(make_frame(1), 2 * DT), "duplicate_frame_hold")
    detector.output = ()
    assert run(pipeline, 3).logical_command == DRIVE


def test_import_does_not_load_torch():
    code = (
        "import sys, autocar_delivery.integration\n"
        "print(sorted({'torch', 'ultralytics', 'onnxruntime'} & set(sys.modules)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "[]"


# --- replay ---


class ImageRecorder(FakePredictor):
    def __init__(self):
        super().__init__()
        self.pixels = []

    def predict(self, frame):
        self.pixels.append(tuple(frame.image[-1, -1].tolist()))
        return super().predict(frame)


def write_manifest(folder: Path, rows, size=(64, 48), color=(10, 20, 200)) -> Path:
    """Write one solid BGR image per (steering, throttle, timestamp_s) row."""
    folder.mkdir(parents=True)
    with (folder / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "steering", "throttle", "timestamp_s"])
        for index, row in enumerate(rows):
            image = np.full((size[1], size[0], 3), color, dtype=np.uint8)
            (folder / f"{index}.png").write_bytes(cv2.imencode(".png", image)[1].tobytes())
            writer.writerow([f"{index}.png", *row])
    return folder / "manifest.csv"


def write_video(path: Path, frame_count: int, fps: float = 8.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir:  # ASCII path: safe with every OpenCV backend
        temp_path = Path(temp_dir) / "source.mp4"
        writer = cv2.VideoWriter(str(temp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
        assert writer.isOpened()
        for _ in range(frame_count):
            writer.write(np.full((48, 64, 3), 100, dtype=np.uint8))
        writer.release()
        shutil.copyfile(temp_path, path)
    return path


def read_video(path: Path) -> tuple[list[np.ndarray], float]:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = shutil.copyfile(path, Path(temp_dir) / "copy.mp4")
        capture = cv2.VideoCapture(str(temp_path))
        fps, frames = capture.get(cv2.CAP_PROP_FPS), []
        while (read := capture.read())[0]:
            frames.append(read[1])
        capture.release()
    return frames, fps


def test_replay_manifest_reports_errors_against_ground_truth(tmp_path):
    # The fake drives (0.3, 0.4). The last frame brakes, so its large error must not count.
    rows = [(0.3, 0.4, 10.0), (0.1, 0.5, 10.25), (0.7, 0.1, 10.5), (-0.8, 0.0, 10.75)]
    manifest = write_manifest(tmp_path / "주행 데이터", rows)
    pipeline = make_pipeline(detector=StubZoneDetector({3: [PICKUP]}), mission=QUICK)
    report = replay_manifest(manifest, pipeline)

    assert report.source == str(manifest)
    assert (report.total_frames, report.brake_frames, report.error_frames) == (4, 1, 0)
    assert (report.completed_deliveries, report.final_state) == (0, "PICKUP_WAIT")
    assert report.transitions == (
        StateTransition(None, 10.0, "IDLE", "DRIVING_TO_PICKUP", "start", 0),
        StateTransition(3, 10.75, "DRIVING_TO_PICKUP", "PICKUP_WAIT", "pickup_confirmed", 0),
    )
    assert report.steering_mae == pytest.approx(0.2)
    assert report.steering_rmse == pytest.approx(0.2581989)
    assert report.throttle_mae == pytest.approx(0.4 / 3)


def test_replay_latency_metrics_cover_the_pipeline(tmp_path):
    manifest = write_manifest(tmp_path / "m", [(0.0, 0.0, "")] * 3)
    report = replay_manifest(manifest, make_pipeline(FakePredictor(sleep_s=0.02)))
    assert 15 < report.p50_total_latency_ms <= report.p95_total_latency_ms
    assert report.effective_fps == pytest.approx(1000 / report.mean_total_latency_ms)
    assert report.effective_fps < 60


@pytest.mark.parametrize(
    ("timestamps", "fps", "expected_s"),
    [
        ((5.0, 5.25, 6.0), None, 6.0),
        ((5.0, "", 6.0), None, 2 / 8),  # incomplete: synthesized at the camera fps
        ((5.0, 6.0, 1.0), 4.0, 2 / 4),  # sessions merged: time jumps back
        ((5.0, 5.0, 5.0), 4.0, 2 / 4),  # distinct images must not look like duplicate frames
    ],
)
def test_replay_manifest_timeline(tmp_path, timestamps, fps, expected_s):
    manifest = write_manifest(tmp_path / "m", [(0.0, 0.0, t) for t in timestamps])
    predictor = FakePredictor()
    pipeline = make_pipeline(predictor, StubZoneDetector({2: [PICKUP]}), QUICK)
    report = replay_manifest(manifest, pipeline, fps=fps)
    assert predictor.frame_ids == [0, 1, 2]
    assert report.transitions[-1].timestamp_s == expected_s


@pytest.mark.parametrize(
    ("color_order", "pixel"), [("BGR", (10, 20, 200)), ("RGB", (200, 20, 10))]
)
def test_replay_feeds_frames_in_the_camera_color_order(tmp_path, color_order, pixel):
    config = replace(CONFIG, camera=replace(CONFIG.camera, color_order=color_order))
    predictor = ImageRecorder()
    pipeline = AutonomousDeliveryPipeline(config, predictor, FakeDetector())
    replay_manifest(write_manifest(tmp_path / "m", [(0.0, 0.0, 0.0)]), pipeline)
    assert predictor.pixels == [pixel]


def test_replay_counts_failed_frames_and_has_no_driving_error_metrics(tmp_path):
    manifest = write_manifest(tmp_path / "m", [(0.1, 0.1, 0.0), (0.1, 0.1, 0.125)])
    report = replay_manifest(manifest, make_pipeline(FakePredictor(RuntimeError("boom"))))
    assert (report.brake_frames, report.error_frames) == (2, 2)
    assert (report.steering_mae, report.steering_rmse, report.throttle_mae) == (None, None, None)


def test_replay_without_auto_start_stays_idle(tmp_path):
    manifest = write_manifest(tmp_path / "m", [(0.1, 0.1, 0.0)] * 2)
    report = replay_manifest(manifest, make_pipeline(), auto_start=False)
    assert (report.final_state, report.brake_frames, report.transitions) == ("IDLE", 2, ())


def test_replay_manifest_data_root_and_max_frames(tmp_path):
    manifest = write_manifest(tmp_path / "images", [(0.1, 0.1, t) for t in (0.0, 0.1, 0.2)])
    moved = shutil.move(manifest, tmp_path / "moved.csv")
    pipeline = make_pipeline()
    report = replay_manifest(moved, pipeline, data_root=tmp_path / "images", max_frames=2)
    assert report.total_frames == 2


def test_replay_manifest_rejects_unusable_input(tmp_path):
    with pytest.raises(ValueError, match="no frames"):
        replay_manifest(write_manifest(tmp_path / "empty", []), make_pipeline())
    manifest = write_manifest(tmp_path / "m", [(0.1, 0.1, 0.0)] * 2)
    with pytest.raises(ValueError, match="fps"):
        replay_manifest(manifest, make_pipeline(), fps=-1.0)
    (tmp_path / "m" / "1.png").unlink()
    predictor = FakePredictor()
    with pytest.raises(FileNotFoundError):
        replay_manifest(manifest, make_pipeline(predictor))
    assert predictor.frame_ids == []  # found before replaying, not halfway through


def test_replay_manifest_video_keeps_frames_of_other_sizes(tmp_path):
    manifest = write_manifest(tmp_path / "m", [(0.1, 0.1, 0.0), (0.1, 0.1, 0.1)])
    larger = np.zeros((96, 128, 3), dtype=np.uint8)
    (tmp_path / "m" / "1.png").write_bytes(cv2.imencode(".png", larger)[1].tobytes())
    replay_manifest(manifest, make_pipeline(), output_video=tmp_path / "out.mp4")
    assert [frame.shape for frame in read_video(tmp_path / "out.mp4")[0]] == [(48, 64, 3)] * 2


def test_replay_video_writes_an_annotated_copy_under_a_korean_path(tmp_path):
    source = write_video(tmp_path / "트랙 영상" / "주행.mp4", 12)
    output = tmp_path / "결과" / "주석.mp4"
    pipeline = make_pipeline(detector=StubZoneDetector({4: [PICKUP]}), mission=QUICK)
    report = replay_video(source, pipeline, output_video=output)

    assert (report.source, report.total_frames, report.steering_mae) == (str(source), 12, None)
    assert [(t.frame_id, t.timestamp_s, t.reason) for t in report.transitions] == [
        (None, 0.0, "start"),
        (4, 0.5, "pickup_confirmed"),
        (5, 0.625, "pickup_resumed"),
    ]
    frames, fps = read_video(output)
    assert (len(frames), frames[0].shape, fps) == (12, (48, 64, 3), 8.0)
    assert abs(int(frames[0][0, -1, 0]) - 100) > 50  # status bar
    assert np.abs(frames[0][30:].astype(int) - 100).max() < 20  # rest of the image is kept


def test_replay_video_limits_frames_and_overrides_fps(tmp_path):
    source = write_video(tmp_path / "주행.mp4", 12)
    pipeline = make_pipeline(detector=StubZoneDetector({2: [PICKUP]}), mission=QUICK)
    report = replay_video(source, pipeline, fps_override=4.0, max_frames=3)
    assert (report.total_frames, report.transitions[-1].timestamp_s) == (3, 0.5)


def test_replay_never_overwrites_an_existing_video(tmp_path):
    source = write_video(tmp_path / "raw.mp4", 2)
    before = source.read_bytes()
    with pytest.raises(FileExistsError):
        replay_video(source, make_pipeline(), output_video=source)
    assert source.read_bytes() == before


def test_replay_video_reports_unusable_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        replay_video(tmp_path / "없음.mp4", make_pipeline())
    (tmp_path / "깨짐.mp4").write_bytes(b"not a video")
    with pytest.raises(RuntimeError, match="cannot open video"):
        replay_video(tmp_path / "깨짐.mp4", make_pipeline())
    source = write_video(tmp_path / "주행.mp4", 2)
    with pytest.raises(RuntimeError, match="cannot write video"):
        replay_video(source, make_pipeline(), output_video=tmp_path / "out.unknown")
    assert not (tmp_path / "out.unknown").exists()


def test_render_debug_frame_draws_boxes_on_a_copy():
    invalid = replace(PICKUP, bbox_xyxy=(math.nan, 0.0, 1.0, 1.0))
    large = replace(PICKUP, bbox_xyxy=(100.0, 200.0, 300.0, 400.0), frame_width=640)
    tick = replace(run(started(), 0), detections=(large, invalid))
    image = np.full((480, 640, 3), 100, dtype=np.uint8)
    rendered = render_debug_frame(image, tick)
    assert (image == 100).all()
    assert (rendered[300, 100] != 100).any() and (rendered[400, 200] != 100).any()  # box edges
    assert (rendered[300, 200] == 100).all() and (rendered[440:] == 100).all()  # not filled


# --- replay CLI ---


@pytest.fixture
def checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from dataclasses import asdict

    from autocar_delivery.e2e import build_e2e_model

    path = tmp_path / "pretrain.pt"
    torch.save(
        {
            "model_name": "pilotnet_lite",
            "state_dict": build_e2e_model().state_dict(),
            "preprocess_config": asdict(_DEFAULT.e2e_preprocess),
            "stage": "pretrain",
        },
        path,
    )
    return path


CLI_CONFIG = ["--config", str(REPO / "configs" / "default.yaml")]


def test_cli_replays_a_manifest_with_a_checkpoint(tmp_path, checkpoint, capsys):
    manifest = write_manifest(tmp_path / "주행", [(0.1, 0.1, t) for t in (0.0, 0.1, 0.2)])
    report_json = tmp_path / "결과" / "report.json"
    args = [*CLI_CONFIG, "--manifest", str(manifest), "--e2e-checkpoint", str(checkpoint)]
    with pytest.raises(ValueError, match="pretrain"):
        main(args)
    main([*args, "--allow-pretrain", "--max-frames", "2", "--report-json", str(report_json)])
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out) == report
    assert (report["total_frames"], report["error_frames"]) == (2, 0)
    assert report["transitions"][0]["to_state"] == "DRIVING_TO_PICKUP"
    assert report["steering_mae"] >= 0


def test_cli_replays_a_video_with_onnx_models(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    loaded = []

    def fake_loader(result):
        return lambda path, app_cfg: loaded.append(path) or result

    detector = FakeDetector((replace(PICKUP, confidence=1.0),))
    monkeypatch.setattr("autocar_delivery.e2e.OnnxE2EPredictor", fake_loader(FakePredictor()))
    monkeypatch.setattr("autocar_delivery.detect.OnnxZoneDetector", fake_loader(detector))
    source, output = write_video(tmp_path / "주행.mp4", 4), tmp_path / "주석.mp4"
    args = ["--video", str(source), "--e2e-onnx", "e2e.onnx", "--detect-onnx", "zone.onnx"]
    main([*CLI_CONFIG, *args, "--output-video", str(output)])
    assert sorted(loaded) == ["e2e.onnx", "zone.onnx"]
    assert detector.frame_ids
    assert json.loads(capsys.readouterr().out)["total_frames"] == 4
    assert len(read_video(output)[0]) == 4


@pytest.mark.parametrize(
    "args",
    [
        ["--e2e-onnx", "a.onnx"],
        ["--manifest", "a.csv"],
        ["--manifest", "a.csv", "--video", "a.mp4", "--e2e-onnx", "a.onnx"],
    ],
)
def test_cli_requires_one_source_and_one_model(args, capsys):
    with pytest.raises(SystemExit):
        main([*CLI_CONFIG, *args])
