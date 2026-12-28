"""Pickup/Delivery zone detectors that return shared Detection objects."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from autocar_delivery.config import AppConfig, MissionConfig
from autocar_delivery.detect.postprocess import decode_yolo_output, preprocess_detector_frame
from autocar_delivery.types import Detection, Frame


class ZoneDetector(Protocol):
    def detect(self, frame: Frame) -> list[Detection]: ...


def mission_class_names(mission_cfg: MissionConfig) -> dict[int, str]:
    """Return the class ID to name mapping shared by training, detection, and the mission."""
    return {
        mission_cfg.pickup_class_id: mission_cfg.pickup_class_name,
        mission_cfg.delivery_class_id: mission_cfg.delivery_class_name,
    }


class OnnxZoneDetector:
    """Runs a YOLOv8/YOLO11 ONNX model exported with nms=None; see decode_yolo_output.

    input_size is (width, height) and must match the export. Errors in detect() propagate, so
    the caller must stop the vehicle on them.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        app_cfg: AppConfig,
        input_size: tuple[int, int] = (640, 640),
        conf_threshold: float | None = None,
        iou_threshold: float = 0.45,
        providers: Sequence[str] | None = None,
    ) -> None:
        if conf_threshold is None:
            conf_threshold = app_cfg.mission.min_confidence
        if not 0.0 < conf_threshold <= 1.0:
            raise ValueError(f"conf_threshold must be in (0, 1], got {conf_threshold}")
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be in [0, 1], got {iou_threshold}")
        import onnxruntime

        self._cfg = app_cfg
        self._input_size = input_size
        self._conf_threshold = conf_threshold
        self._iou_threshold = iou_threshold
        self._session = onnxruntime.InferenceSession(
            str(onnx_path), providers=list(providers) if providers else ["CPUExecutionProvider"]
        )
        inputs = self._session.get_inputs()
        self._input_name = inputs[0].name if inputs else "images"

    def detect(self, frame: Frame) -> list[Detection]:
        blob, letterbox = preprocess_detector_frame(
            frame.image, self._input_size, input_color_order=self._cfg.camera.color_order
        )
        raw_output = self._session.run(None, {self._input_name: blob})[0]
        return decode_yolo_output(
            raw_output,
            letterbox,
            class_names=mission_class_names(self._cfg.mission),
            conf_threshold=self._conf_threshold,
            iou_threshold=self._iou_threshold,
        )


class StubZoneDetector:
    """Returns preset detections by frame_id, for offline mission replay and tests."""

    def __init__(
        self,
        detections_by_frame: dict[int, Sequence[Detection]] | None = None,
        default_detections: Sequence[Detection] = (),
    ) -> None:
        self._detections_by_frame = detections_by_frame or {}
        self._default_detections = default_detections

    def detect(self, frame: Frame) -> list[Detection]:
        return list(self._detections_by_frame.get(frame.frame_id, self._default_detections))
