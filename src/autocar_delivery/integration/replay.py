"""Headless offline replay of recorded manifests and videos through the driving pipeline.

Replay is open loop: recorded frames keep coming whatever the pipeline commands, so it checks
mission logic, inference and latency, not how the vehicle would actually move.
"""

import argparse
import json
import math
import shutil
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from itertools import count, islice
from pathlib import Path

import cv2
import numpy as np

from autocar_delivery.config import AppConfig, load_config
from autocar_delivery.control import is_valid_detection
from autocar_delivery.dataset.inspector import ManifestRow, read_manifest_rows, require_images
from autocar_delivery.detect import StubZoneDetector, ZoneDetector
from autocar_delivery.integration.pipeline import (
    AutonomousDeliveryPipeline,
    E2EPredictor,
    PipelineTickResult,
)
from autocar_delivery.types import Frame, MissionState


@dataclass(frozen=True)
class StateTransition:
    frame_id: int | None  # None: caused by start(), not by a frame
    timestamp_s: float
    from_state: str
    to_state: str
    reason: str
    completed_deliveries: int


@dataclass(frozen=True)
class ReplayReport:
    source: str
    total_frames: int
    completed_deliveries: int
    final_state: str
    brake_frames: int
    error_frames: int
    transitions: tuple[StateTransition, ...]
    mean_total_latency_ms: float  # latencies are measured on this host, not on the vehicle
    p50_total_latency_ms: float
    p95_total_latency_ms: float
    effective_fps: float  # pipeline only, without image decoding and video writing
    # Against the manifest, on non-braking frames; None without any. Commands are clamped to
    # control_limits, the recorded values are not.
    steering_mae: float | None = None
    steering_rmse: float | None = None
    throttle_mae: float | None = None


def render_debug_frame(image_bgr: np.ndarray, tick: PipelineTickResult) -> np.ndarray:
    """Return a copy of the image with detection boxes and a status bar."""
    canvas = image_bgr.copy()
    scale = canvas.shape[1] / 640
    line_height = max(8, round(20 * scale))
    bar_height = 2 * line_height + line_height // 3

    def put_text(text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, color, 1)

    for det in filter(is_valid_detection, tick.detections):
        x1, y1, x2, y2 = map(round, det.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label_y = max(y1 - 4, bar_height + line_height)
        put_text(f"{det.class_name} {det.confidence:.2f}", x1, label_y, (0, 255, 0))

    command = tick.logical_command
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], bar_height), (0, 0, 0), cv2.FILLED)
    lines = (
        f"{tick.state.value}  deliveries {tick.completed_deliveries}  {tick.reason}",
        f"steer {command.steering:+.2f}  throttle {command.throttle:.2f}  brake {command.brake}",
    )
    for number, line in enumerate(lines, start=1):
        put_text(line, 4, number * line_height, (0, 0, 255) if command.brake else (255, 255, 255))
    return canvas


@contextmanager
def _open_video_writer(
    output_path: str | Path, fps: float
) -> Iterator[Callable[[np.ndarray], None]]:
    """Yield a function that appends a BGR frame; the video appears only if all went well."""
    output_path = Path(output_path)
    if output_path.exists():  # it could be a raw recording, even the replayed one
        raise FileExistsError(f"refusing to overwrite existing file: {output_path}")
    with tempfile.TemporaryDirectory() as temp_dir:
        # Some OpenCV backends on Windows fail on non-ASCII paths, such as this repo's folder.
        temp_path = Path(temp_dir) / f"replay{output_path.suffix}"
        writer = cv2.VideoWriter()
        size = None

        def write(image_bgr: np.ndarray) -> None:
            nonlocal size
            if size is None:
                size = image_bgr.shape[1], image_bgr.shape[0]
                writer.open(str(temp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                if not writer.isOpened():
                    raise RuntimeError(f"cannot write video: {output_path}")
            # OpenCV silently drops frames of any other size.
            writer.write(cv2.resize(image_bgr, size))

        try:
            yield write
        finally:
            writer.release()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(temp_path, output_path)


@contextmanager
def _open_video_capture(video_path: Path) -> Iterator[cv2.VideoCapture]:
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")
    with tempfile.TemporaryDirectory() as temp_dir:
        readable_path = video_path
        if not str(video_path).isascii():  # fails with some OpenCV backends
            readable_path = Path(temp_dir) / f"source{video_path.suffix}"
            shutil.copyfile(video_path, readable_path)
        capture = cv2.VideoCapture(str(readable_path))
        try:
            if not capture.isOpened():
                raise RuntimeError(f"cannot open video: {video_path}")
            yield capture
        finally:
            capture.release()


def _read_video_frames(
    capture: cv2.VideoCapture, fps: float
) -> Iterator[tuple[np.ndarray, float]]:
    for index in count():
        ok, image = capture.read()
        if not ok:
            return
        yield image, index / fps


def _read_image(path: Path) -> np.ndarray:
    # Not cv2.imread: on Windows it cannot open non-ASCII paths.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


def _require_fps(fps: float) -> float:
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"fps must be finite and > 0, got {fps}")
    return fps


def _timeline(rows: Sequence[ManifestRow], fps: float) -> list[float]:
    """Return the recorded timestamps, or evenly spaced ones if those are not a timeline.

    They must strictly increase: rows are distinct images (originals and flipped copies share a
    timestamp), but the pipeline would skip inference on equal ones as duplicate frames.
    """
    times = [row.timestamp_s for row in rows]
    if None not in times and all(a < b for a, b in zip(times, times[1:])):
        return times
    return [index / fps for index in range(len(rows))]


def _replay(
    source: str | Path,
    frames: Iterable[tuple[np.ndarray, float]],  # (BGR image, timestamp_s)
    pipeline: AutonomousDeliveryPipeline,
    fps: float,
    auto_start: bool,
    output_video: str | Path | None,
    truth: Sequence[ManifestRow] = (),
) -> ReplayReport:
    ticks: list[PipelineTickResult] = []
    transitions: list[StateTransition] = []
    with _open_video_writer(output_video, fps) if output_video else nullcontext() as write:
        for frame_id, (image_bgr, now_s) in enumerate(frames):
            state = pipeline.state
            if frame_id == 0 and auto_start and state is MissionState.IDLE:
                pipeline.start(now_s)
                transitions.append(
                    StateTransition(
                        None,
                        now_s,
                        state.value,
                        pipeline.state.value,
                        "start",
                        pipeline.completed_deliveries,
                    )
                )
                state = pipeline.state
            image = image_bgr
            if pipeline._cfg.camera.color_order == "RGB":  # what the live camera would deliver
                image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            tick = pipeline.process_frame(Frame(image, now_s, frame_id), now_s)
            ticks.append(tick)
            if tick.state is not state:
                transitions.append(
                    StateTransition(
                        frame_id,
                        now_s,
                        state.value,
                        tick.state.value,
                        tick.reason,
                        tick.completed_deliveries,
                    )
                )
            if write is not None:
                write(render_debug_frame(image_bgr, tick))
        if not ticks:
            raise ValueError(f"no frames in {source}")

    latencies = np.array([tick.total_latency_ms for tick in ticks])
    mean_ms = float(latencies.mean())
    driven = [
        (tick.logical_command, row)
        for tick, row in zip(ticks, truth)
        if not tick.logical_command.brake
    ]
    steering_mae = steering_rmse = throttle_mae = None
    if driven:
        steering_errors = np.array([command.steering - row.steering for command, row in driven])
        throttle_errors = np.array([command.throttle - row.throttle for command, row in driven])
        steering_mae = float(np.abs(steering_errors).mean())
        steering_rmse = float(np.sqrt((steering_errors**2).mean()))
        throttle_mae = float(np.abs(throttle_errors).mean())
    return ReplayReport(
        source=str(source),
        total_frames=len(ticks),
        completed_deliveries=pipeline.completed_deliveries,
        final_state=pipeline.state.value,
        brake_frames=sum(tick.logical_command.brake for tick in ticks),
        error_frames=sum(tick.error is not None for tick in ticks),
        transitions=tuple(transitions),
        mean_total_latency_ms=mean_ms,
        p50_total_latency_ms=float(np.percentile(latencies, 50)),
        p95_total_latency_ms=float(np.percentile(latencies, 95)),
        effective_fps=1000.0 / mean_ms if mean_ms > 0 else 0.0,
        steering_mae=steering_mae,
        steering_rmse=steering_rmse,
        throttle_mae=throttle_mae,
    )


def replay_manifest(
    manifest_csv: str | Path,
    pipeline: AutonomousDeliveryPipeline,
    fps: float | None = None,
    auto_start: bool = True,
    output_video: str | Path | None = None,
    data_root: str | Path | None = None,
    max_frames: int | None = None,
) -> ReplayReport:
    """Replay a recorded manifest and compare the commands with the recorded ones.

    fps (default: the camera's) is used for output_video, and for timing if the manifest has no
    strictly increasing timestamps. An existing output_video is never overwritten.
    """
    fps = _require_fps(pipeline._cfg.camera.fps if fps is None else fps)
    rows = list(islice(read_manifest_rows(manifest_csv, data_root), max_frames))
    require_images(rows)
    frames = ((_read_image(row.image_path), t) for row, t in zip(rows, _timeline(rows, fps)))
    return _replay(manifest_csv, frames, pipeline, fps, auto_start, output_video, truth=rows)


def replay_video(
    video_path: str | Path,
    pipeline: AutonomousDeliveryPipeline,
    fps_override: float | None = None,
    max_frames: int | None = None,
    auto_start: bool = True,
    output_video: str | Path | None = None,
) -> ReplayReport:
    """Replay a video file with evenly spaced timestamps.

    fps_override replaces the file's own frame rate. An existing output_video is never
    overwritten.
    """
    with _open_video_capture(Path(video_path)) as capture:
        if fps_override is None:  # some containers report 0
            fps_override = capture.get(cv2.CAP_PROP_FPS) or pipeline._cfg.camera.fps
        fps = _require_fps(fps_override)
        frames = islice(_read_video_frames(capture, fps), max_frames)
        return _replay(video_path, frames, pipeline, fps, auto_start, output_video)


def _load_e2e_predictor(args: argparse.Namespace, app_cfg: AppConfig) -> E2EPredictor:
    # Imported here because autocar_delivery.e2e loads torch.
    from autocar_delivery.e2e import OnnxE2EPredictor, PyTorchE2EPredictor

    if args.e2e_onnx:
        return OnnxE2EPredictor(args.e2e_onnx, app_cfg)
    return PyTorchE2EPredictor(args.e2e_checkpoint, app_cfg, args.device, args.allow_pretrain)


def _load_zone_detector(args: argparse.Namespace, app_cfg: AppConfig) -> ZoneDetector:
    if not args.detect_onnx:
        return StubZoneDetector()
    from autocar_delivery.detect import OnnxZoneDetector

    return OnnxZoneDetector(args.detect_onnx, app_cfg)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay a recorded drive through the full pipeline, without a vehicle."
    )
    parser.add_argument("--config", required=True, help="app config YAML")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", help="recorded manifest.csv")
    source.add_argument("--video", help="recorded video file")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--e2e-checkpoint", help="PyTorch checkpoint (.pt)")
    model.add_argument("--e2e-onnx", help="exported E2E model (.onnx)")
    parser.add_argument(
        "--allow-pretrain",
        action="store_true",
        help="accept a 'pretrain' stage checkpoint, for offline diagnostics only",
    )
    parser.add_argument("--detect-onnx", help="zone detector; without it no zone is ever detected")
    parser.add_argument("--device", default="cpu", help="torch device for --e2e-checkpoint")
    parser.add_argument("--output-video", help="write an annotated video to this new file")
    parser.add_argument("--report-json", help="also write the report to this file")
    parser.add_argument("--max-frames", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    app_cfg = load_config(args.config)
    pipeline = AutonomousDeliveryPipeline(
        app_cfg, _load_e2e_predictor(args, app_cfg), _load_zone_detector(args, app_cfg)
    )
    replay = replay_manifest if args.manifest else replay_video
    report = replay(
        args.manifest or args.video,
        pipeline,
        max_frames=args.max_frames,
        output_video=args.output_video,
    )
    text = json.dumps(asdict(report), indent=2, ensure_ascii=False)
    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
