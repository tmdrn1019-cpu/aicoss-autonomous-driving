import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from autocar_delivery.config import AppConfig, MissionConfig, load_config
from autocar_delivery.control.stop_controller import matches_target_zone
from autocar_delivery.detect import (
    LetterboxInfo,
    OnnxZoneDetector,
    StubZoneDetector,
    decode_yolo_output,
    letterbox_image,
    mission_class_names,
    nms_xyxy,
    preprocess_detector_frame,
    write_yolo_dataset_yaml,
)
from autocar_delivery.types import Detection, Frame

REPO = Path(__file__).parents[1]
NONFINITE = (math.nan, math.inf, -math.inf)
NAMES = {0: "pickup_zone", 1: "delivery_zone"}
# 640x480 inside 640x640: unscaled, with 80 px above and below.
LETTERBOX = LetterboxInfo(1.0, 0.0, 80.0, 640, 480, 640, 640)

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


def solid_image(width: int, height: int, color=(255, 255, 255)) -> np.ndarray:
    return np.full((height, width, 3), color, dtype=np.uint8)


def yolo_output(*anchors) -> np.ndarray:
    """Build a (1, 4 + C, N) export output from (cx, cy, w, h, *class_scores) anchors."""
    return np.array(anchors, dtype=np.float32).T[None]


# --- letterbox and preprocessing ---


@pytest.mark.parametrize(
    ("orig", "input_size", "scale", "pad", "content"),
    [
        ((640, 480), (640, 640), 1.0, (0, 80), (640, 480)),
        ((480, 640), (640, 640), 1.0, (80, 0), (480, 640)),
        ((1280, 720), (640, 640), 0.5, (0, 140), (640, 360)),
        ((640, 480), (640, 384), 0.8, (64, 0), (512, 384)),
        ((160, 120), (640, 640), 4.0, (0, 80), (640, 480)),
        ((128, 122), (64, 64), 0.5, (0, 1), (64, 61)),  # odd padding: 1 above, 2 below
        ((640, 1), (64, 64), 0.1, (0, 31), (64, 1)),  # never resized to zero height
    ],
)
def test_letterbox_keeps_aspect_ratio_and_centers(orig, input_size, scale, pad, content):
    canvas, info = letterbox_image(solid_image(*orig), input_size)
    assert info == LetterboxInfo(pytest.approx(scale), *map(float, pad), *orig, *input_size)
    expected = np.full((input_size[1], input_size[0], 3), 114, dtype=np.uint8)
    expected[pad[1] : pad[1] + content[1], pad[0] : pad[0] + content[0]] = 255
    np.testing.assert_array_equal(canvas, expected)


def test_letterbox_pad_value():
    assert letterbox_image(solid_image(4, 2), (4, 4), pad_value=7)[0][0, 0].tolist() == [7, 7, 7]


@pytest.mark.parametrize("shape", [(48, 64), (48, 64, 4), (0, 64, 3), (48, 0, 3), (1, 48, 64, 3)])
def test_invalid_image_shape_is_rejected(shape):
    with pytest.raises(ValueError, match="image"):
        letterbox_image(np.zeros(shape, dtype=np.uint8))


@pytest.mark.parametrize("input_size", [(0, 640), (640, 0), (-1, 640)])
def test_invalid_input_size_is_rejected(input_size):
    with pytest.raises(ValueError, match="input_size"):
        letterbox_image(solid_image(64, 48), input_size)


@pytest.mark.parametrize(
    ("order", "expected_rgb"), [("BGR", (0.0, 0.2, 1.0)), ("RGB", (1.0, 0.2, 0.0))]
)
def test_preprocess_makes_a_scaled_rgb_nchw_blob(order, expected_rgb):
    blob, info = preprocess_detector_frame(solid_image(640, 480, (255, 51, 0)), (640, 640), order)
    assert (blob.shape, blob.dtype) == ((1, 3, 640, 640), np.float32)
    assert blob.flags["C_CONTIGUOUS"]
    assert info == LETTERBOX
    np.testing.assert_allclose(blob[0, :, 320, 320], expected_rgb, atol=1e-6)
    np.testing.assert_allclose(blob[0, :, 0, 0], [114 / 255] * 3, atol=1e-6)


def test_preprocess_blob_is_height_then_width():
    assert preprocess_detector_frame(solid_image(64, 48), (320, 192))[0].shape == (1, 3, 192, 320)


def test_preprocess_rejects_bad_color_order_and_dtype():
    with pytest.raises(ValueError, match="input_color_order"):
        preprocess_detector_frame(solid_image(64, 48), input_color_order="GBR")
    with pytest.raises(ValueError, match="uint8"):
        preprocess_detector_frame(np.zeros((48, 64, 3), dtype=np.float32))


# --- NMS ---


def test_nms_keeps_best_overlapping_and_all_separate_boxes():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 8], [20, 20, 30, 30]], dtype=np.float32)
    assert nms_xyxy(boxes, np.array([0.8, 0.9, 0.95]), 0.45) == [2, 1]


def test_nms_suppresses_only_above_the_threshold():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 5]])  # IoU is exactly 0.5
    scores = np.array([0.9, 0.8])
    assert nms_xyxy(boxes, scores, 0.5) == [0, 1]
    assert nms_xyxy(boxes, scores, 0.49) == [0]


def test_nms_suppressed_box_does_not_suppress_others():
    # Neighbors overlap with IoU 1/3; the first and last do not overlap at all.
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [10, 0, 20, 10]])
    assert nms_xyxy(boxes, np.array([0.9, 0.8, 0.7]), 0.3) == [0, 2]


def test_nms_empty_input():
    assert nms_xyxy(np.empty((0, 4)), np.empty(0)) == []


def test_nms_zero_area_boxes_do_not_divide_by_zero():
    boxes = np.array([[5, 5, 5, 5], [5, 5, 5, 5], [0, 0, 10, 10]])
    with np.errstate(all="raise"):
        assert nms_xyxy(boxes, np.array([0.9, 0.8, 0.7])) == [0, 1, 2]


@pytest.mark.parametrize("bad", NONFINITE)
def test_nms_ignores_nonfinite_entries(bad):
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, bad, 10]])
    with np.errstate(all="raise"):
        assert nms_xyxy(boxes, np.array([bad, 0.5, 0.9])) == [1]


@pytest.mark.parametrize("iou", [-0.1, 1.1, math.nan])
def test_nms_rejects_invalid_threshold(iou):
    with pytest.raises(ValueError, match="iou_threshold"):
        nms_xyxy(np.empty((0, 4)), np.empty(0), iou)


@pytest.mark.parametrize(("boxes", "scores"), [((2, 5), (2,)), ((2, 4), (3,)), ((4,), (1,))])
def test_nms_rejects_mismatched_shapes(boxes, scores):
    with pytest.raises(ValueError, match="shape"):
        nms_xyxy(np.zeros(boxes), np.zeros(scores))


# --- decoding ---


@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("channels_first", [True, False])
def test_decode_accepts_both_layouts(batched, channels_first):
    raw = yolo_output((320, 320, 100, 80, 0.875, 0.125), (100, 200, 40, 20, 0.0, 0.75))
    raw = raw if channels_first else raw.transpose(0, 2, 1)
    assert decode_yolo_output(raw if batched else raw[0], LETTERBOX, NAMES) == [
        Detection(0, "pickup_zone", 0.875, (270.0, 200.0, 370.0, 280.0), 640, 480),
        Detection(1, "delivery_zone", 0.75, (80.0, 110.0, 120.0, 130.0), 640, 480),
    ]


def test_decode_treats_a_square_output_as_channels_first():
    anchors = [(320, 320, 100, 80, 0.875, 0.125)] + [(0, 0, 0, 0, 0, 0)] * 5
    raw = yolo_output(*anchors)
    assert raw.shape == (1, 6, 6)
    assert [d.confidence for d in decode_yolo_output(raw, LETTERBOX, NAMES)] == [0.875]


def test_decode_undoes_scale_and_padding():
    letterbox = LetterboxInfo(0.5, 0.0, 140.0, 1280, 720, 640, 640)
    (det,) = decode_yolo_output(yolo_output((100, 200, 50, 20, 0.0, 0.75)), letterbox, NAMES)
    assert det == Detection(1, "delivery_zone", 0.75, (150.0, 100.0, 250.0, 140.0), 1280, 720)
    letterbox = LetterboxInfo(1.0, 80.0, 0.0, 480, 640, 640, 640)
    (det,) = decode_yolo_output(yolo_output((100, 200, 40, 20, 0.0, 0.75)), letterbox, NAMES)
    assert det.bbox_xyxy == (0.0, 190.0, 40.0, 210.0)


def test_decode_clips_to_the_frame_and_drops_boxes_in_the_padding():
    raw = yolo_output(
        (0, 80, 100, 60, 0.875, 0.0),
        (640, 560, 100, 60, 0.75, 0.0),
        (320, 40, 100, 60, 0.75, 0.0),  # entirely above the image
        (700, 320, 100, 60, 0.75, 0.0),  # entirely right of the image
    )
    assert [d.bbox_xyxy for d in decode_yolo_output(raw, LETTERBOX, NAMES)] == [
        (0.0, 0.0, 50.0, 30.0),
        (590.0, 450.0, 640.0, 480.0),
    ]


def test_decode_runs_nms_per_class():
    box = (320, 320, 100, 80)
    raw = yolo_output((*box, 0.875, 0.0), (*box, 0.0, 0.75), (*box, 0.625, 0.0), (*box, 0.0, 0.5))
    found = [(d.class_id, d.confidence) for d in decode_yolo_output(raw, LETTERBOX, NAMES)]
    assert found == [(0, 0.875), (1, 0.75)]


def test_decode_sorts_by_confidence_then_class_id():
    raw = yolo_output(
        (100, 320, 20, 20, 0.0, 0.5),
        (200, 320, 20, 20, 0.5, 0.0),
        (300, 320, 20, 20, 0.0, 0.75),
        (400, 320, 20, 20, 0.25, 0.0),
    )
    found = [(d.confidence, d.class_id) for d in decode_yolo_output(raw, LETTERBOX, NAMES)]
    assert found == [(0.75, 1), (0.5, 0), (0.5, 1), (0.25, 0)]


def test_decode_confidence_threshold_is_inclusive():
    raw = yolo_output((100, 320, 20, 20, 0.5, 0.0), (300, 320, 20, 20, 0.4375, 0.0))
    found = decode_yolo_output(raw, LETTERBOX, NAMES, conf_threshold=0.5)
    assert [d.confidence for d in found] == [0.5]


def test_decode_drops_unknown_classes():
    names = {0: "pickup_zone", 2: "delivery_zone"}  # the model's class 1 is not a mission zone
    raw = yolo_output((100, 320, 20, 20, 0.5, 0.75, 0.0), (300, 320, 20, 20, 0.0, 0.0, 0.75))
    found = decode_yolo_output(raw, LETTERBOX, names)
    assert [(d.class_id, d.class_name) for d in found] == [(2, "delivery_zone")]


@pytest.mark.parametrize("bad", NONFINITE)
@pytest.mark.parametrize("column", range(6))
def test_decode_ignores_nonfinite_anchors(bad, column):
    broken = [320, 320, 100, 80, 0.875, 0.125]
    broken[column] = bad
    raw = yolo_output(broken, (100, 320, 20, 20, 0.0, 0.75))
    with np.errstate(all="raise"):
        assert [d.confidence for d in decode_yolo_output(raw, LETTERBOX, NAMES)] == [0.75]


@pytest.mark.parametrize("size", [(0, 80), (100, 0), (-100, 80), (100, -80), (-100, -80)])
def test_decode_ignores_boxes_without_positive_size(size):
    assert decode_yolo_output(yolo_output((320, 320, *size, 0.9, 0.0)), LETTERBOX, NAMES) == []


def test_decode_without_anchors():
    assert decode_yolo_output(np.zeros((1, 6, 0), dtype=np.float32), LETTERBOX, NAMES) == []


@pytest.mark.parametrize("shape", [(1, 7, 10), (2, 6, 10), (6,), (1, 1, 6, 10)])
def test_decode_rejects_incompatible_shapes(shape):
    with pytest.raises(ValueError, match="shape"):
        decode_yolo_output(np.zeros(shape, dtype=np.float32), LETTERBOX, NAMES)


def test_decode_rejects_empty_class_names():
    with pytest.raises(ValueError, match="class_names"):
        decode_yolo_output(np.zeros((1, 6, 10), dtype=np.float32), LETTERBOX, {})


def test_decoded_detections_work_with_the_stop_controller():
    # Bottom edges at 400/480 (near) and 200/480 (far); the trigger is 0.75.
    raw = yolo_output((320, 440, 100, 80, 0.875, 0.0), (320, 240, 100, 80, 0.75, 0.0))
    near, far = decode_yolo_output(raw, LETTERBOX, NAMES)
    assert type(near.confidence) is float and all(type(v) is float for v in near.bbox_xyxy)
    assert matches_target_zone(near, 0, MISSION) is True
    assert matches_target_zone(near, 1, MISSION) is False
    assert matches_target_zone(far, 0, MISSION) is False


# --- detectors ---

# IDs and names unlike the defaults, to catch any hard-coded value.
CUSTOM_MISSION = replace(
    MISSION,
    pickup_class_id=2,
    pickup_class_name="픽업",
    delivery_class_id=0,
    delivery_class_name="배달",
)


def app_config(color_order: str = "BGR") -> AppConfig:
    cfg = load_config(REPO / "configs" / "default.yaml")
    camera = replace(cfg.camera, color_order=color_order)
    return replace(cfg, camera=camera, mission=CUSTOM_MISSION)


class FakeSession:
    """Stands in for onnxruntime.InferenceSession, returning a preset raw output."""

    output = yolo_output((0, 0, 0, 0, 0, 0, 0))
    input_names = ("pixels",)

    def __init__(self, path, providers=None):
        self.path, self.providers = path, providers
        FakeSession.last = self

    def get_inputs(self):
        return [SimpleNamespace(name=name) for name in self.input_names]

    def run(self, output_names, inputs):
        self.inputs = inputs
        return [self.output]


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr("onnxruntime.InferenceSession", FakeSession)
    return lambda **attrs: [monkeypatch.setattr(FakeSession, k, v) for k, v in attrs.items()]


def test_mission_class_names_come_from_the_config():
    assert mission_class_names(CUSTOM_MISSION) == {2: "픽업", 0: "배달"}


def test_onnx_detector_maps_output_to_mission_detections(session):
    session(
        output=yolo_output(
            (320, 320, 100, 80, 0.0, 0.0, 0.875),
            (320, 320, 100, 80, 0.75, 0.0, 0.0),
            (100, 320, 20, 20, 0.0, 0.9, 0.0),  # class 1 is not a mission zone
        )
    )
    detector = OnnxZoneDetector(Path("zones.onnx"), app_config())
    box = (270.0, 200.0, 370.0, 280.0)
    assert detector.detect(Frame(solid_image(640, 480), 1.0, 1)) == [
        Detection(2, "픽업", 0.875, box, 640, 480),
        Detection(0, "배달", 0.75, box, 640, 480),
    ]


@pytest.mark.parametrize(
    ("order", "expected_rgb"), [("BGR", (0.0, 0.2, 1.0)), ("RGB", (1.0, 0.2, 0.0))]
)
def test_onnx_detector_feeds_the_named_input_in_camera_color_order(session, order, expected_rgb):
    detector = OnnxZoneDetector("zones.onnx", app_config(order), input_size=(320, 192))
    detector.detect(Frame(solid_image(640, 480, (255, 51, 0)), 1.0, 1))
    ((name, blob),) = FakeSession.last.inputs.items()
    assert (name, blob.shape, blob.dtype) == ("pixels", (1, 3, 192, 320), np.float32)
    np.testing.assert_allclose(blob[0, :, 96, 160], expected_rgb, atol=1e-6)


def test_onnx_detector_falls_back_to_the_ultralytics_input_name(session):
    session(input_names=())
    OnnxZoneDetector("zones.onnx", app_config()).detect(Frame(solid_image(64, 48), 1.0, 1))
    assert list(FakeSession.last.inputs) == ["images"]


def test_onnx_detector_session_arguments(session):
    OnnxZoneDetector(Path("zones.onnx"), app_config())
    assert (FakeSession.last.path, FakeSession.last.providers) == (
        "zones.onnx",
        ["CPUExecutionProvider"],
    )
    OnnxZoneDetector("zones.onnx", app_config(), providers=("CUDAExecutionProvider",))
    assert FakeSession.last.providers == ["CUDAExecutionProvider"]


def test_onnx_detector_thresholds(session):
    # Two boxes with IoU 0.5 and a weak third one; mission.min_confidence is 0.5.
    session(
        output=yolo_output(
            (320, 320, 100, 100, 0.875, 0.0, 0.0),
            (320, 295, 100, 50, 0.5, 0.0, 0.0),
            (100, 320, 20, 20, 0.4375, 0.0, 0.0),
        )
    )
    frame = Frame(solid_image(640, 480), 1.0, 1)

    def confidences(**kwargs):
        detector = OnnxZoneDetector("zones.onnx", app_config(), **kwargs)
        return [d.confidence for d in detector.detect(frame)]

    assert confidences() == [0.875]
    assert confidences(iou_threshold=0.6) == [0.875, 0.5]
    assert confidences(conf_threshold=0.4) == [0.875, 0.4375]


@pytest.mark.parametrize(
    "kwargs",
    [
        *[{"conf_threshold": v} for v in (0.0, -0.1, 1.1, math.nan)],
        *[{"iou_threshold": v} for v in (-0.1, 1.1, math.nan)],
    ],
)
def test_onnx_detector_rejects_invalid_thresholds(session, kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        OnnxZoneDetector("zones.onnx", app_config(), **kwargs)


def test_stub_detector_looks_up_frames_then_falls_back():
    pickup = Detection(0, "pickup_zone", 0.9, (10.0, 10.0, 50.0, 90.0), 100, 100)
    delivery = replace(pickup, class_id=1, class_name="delivery_zone")
    stub = StubZoneDetector({1: (pickup,), 2: ()}, default_detections=(delivery,))
    found = [stub.detect(Frame(solid_image(4, 4), 0.0, frame_id)) for frame_id in (1, 2, 3)]
    assert found == [[pickup], [], [delivery]]
    found[2].clear()  # callers get their own list
    assert stub.detect(Frame(solid_image(4, 4), 0.0, 3)) == [delivery]
    assert StubZoneDetector().detect(Frame(solid_image(4, 4), 0.0, 1)) == []


# --- dataset YAML ---


def test_dataset_yaml_uses_the_mission_classes(tmp_path):
    root = tmp_path / "데이터"
    path = write_yolo_dataset_yaml(tmp_path / "new" / "zones.yaml", root, CUSTOM_MISSION)
    assert path == tmp_path / "new" / "zones.yaml"
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert data == {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "names": {2: "픽업", 0: "배달"},
    }
    assert "픽업" in text  # readable, not escaped


def test_dataset_yaml_custom_splits(tmp_path):
    path = write_yolo_dataset_yaml(str(tmp_path / "z.yaml"), "zones", MISSION, "a/train", "b/val")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert (data["path"], data["train"], data["val"]) == ("zones", "a/train", "b/val")


# --- edge footprint ---


def test_importing_detect_loads_no_heavy_packages():
    # A fresh interpreter, because other tests in this process may import torch.
    code = (
        "import sys, autocar_delivery.detect\n"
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
