"""NumPy/OpenCV pre- and postprocessing for YOLOv8/YOLO11 ONNX detection models."""

from dataclasses import dataclass

import cv2
import numpy as np

from autocar_delivery.config import COLOR_ORDERS
from autocar_delivery.types import Detection


@dataclass(frozen=True)
class LetterboxInfo:
    scale: float
    pad_x: float  # left padding in pixels
    pad_y: float  # top padding in pixels
    orig_width: int
    orig_height: int
    input_width: int
    input_height: int


def letterbox_image(
    image: np.ndarray, input_size: tuple[int, int] = (640, 640), pad_value: int = 114
) -> tuple[np.ndarray, LetterboxInfo]:
    """Fit an HWC image into input_size (width, height), centered and without distortion."""
    input_width, input_height = input_size
    if input_width <= 0 or input_height <= 0:
        raise ValueError(f"input_size must be positive, got {input_size}")
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError(f"expected a non-empty HWC image with 3 channels, got {image.shape}")
    orig_height, orig_width = image.shape[:2]
    scale = min(input_width / orig_width, input_height / orig_height)
    new_width = max(1, round(orig_width * scale))
    new_height = max(1, round(orig_height * scale))
    pad_left = (input_width - new_width) // 2
    pad_top = (input_height - new_height) // 2

    canvas = np.full((input_height, input_width, 3), pad_value, dtype=image.dtype)
    # INTER_LINEAR at every scale, because Ultralytics letterboxes its training images that way.
    canvas[pad_top : pad_top + new_height, pad_left : pad_left + new_width] = cv2.resize(
        image, (new_width, new_height), interpolation=cv2.INTER_LINEAR
    )
    return canvas, LetterboxInfo(
        scale=scale,
        pad_x=float(pad_left),
        pad_y=float(pad_top),
        orig_width=orig_width,
        orig_height=orig_height,
        input_width=input_width,
        input_height=input_height,
    )


def preprocess_detector_frame(
    image: np.ndarray, input_size: tuple[int, int] = (640, 640), input_color_order: str = "BGR"
) -> tuple[np.ndarray, LetterboxInfo]:
    """Return a (1, 3, H, W) float32 RGB blob in [0, 1] and how to undo its letterboxing."""
    if input_color_order not in COLOR_ORDERS:
        raise ValueError(f"input_color_order must be one of {COLOR_ORDERS}")
    if image.dtype != np.uint8:
        raise ValueError(f"image dtype must be uint8, got {image.dtype}")
    canvas, info = letterbox_image(image, input_size)
    if input_color_order == "BGR":
        canvas = canvas[:, :, ::-1]
    chw = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)
    return chw[None] / np.float32(255.0), info


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
    """Greedy NMS; returns kept indices by descending score, skipping non-finite entries."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in [0, 1], got {iou_threshold}")
    if len(boxes) == 0 and len(scores) == 0:
        return []
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),):
        raise ValueError(f"expected shapes (N, 4) and (N,), got {boxes.shape} and {scores.shape}")

    order = np.argsort(-scores, kind="stable")
    order = order[(np.isfinite(boxes).all(axis=1) & np.isfinite(scores))[order]]
    top_left, bottom_right = boxes[:, :2].astype(np.float64), boxes[:, 2:].astype(np.float64)
    kept = []
    while order.size:
        best, rest = order[0], order[1:]
        kept.append(int(best))
        overlap = np.minimum(bottom_right[best], bottom_right[rest]) - np.maximum(
            top_left[best], top_left[rest]
        )
        intersection = overlap.clip(min=0.0).prod(axis=1)
        area_best = (bottom_right[best] - top_left[best]).clip(min=0.0).prod()
        area_rest = (bottom_right[rest] - top_left[rest]).clip(min=0.0).prod(axis=1)
        union = area_best + area_rest - intersection
        # IoU > threshold, multiplied out so that zero-area boxes need no division.
        order = rest[intersection <= iou_threshold * union]
    return kept


def decode_yolo_output(
    raw_output: np.ndarray,
    letterbox: LetterboxInfo,
    class_names: dict[int, str],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> list[Detection]:
    """Decode a raw YOLOv8/YOLO11 output to detections in original-image pixels, best first.

    Accepts (4 + C, N) or (N, 4 + C), optionally with a leading batch axis of 1, where
    C = max(class_names) + 1 and rows are cx, cy, w, h, then C class scores. If both axes equal
    4 + C, the standard Ultralytics channels-first layout is assumed.

    Export the model with the default nms=None. The nms=True and nms=False exports return
    (1, N, 6) rows of x1, y1, x2, y2, score, class; with C = 2 that shape is identical to
    (1, N, 4 + C), so it cannot be rejected here and would give wrong boxes.
    """
    if not class_names:
        raise ValueError("class_names must not be empty")
    channels = 4 + max(class_names) + 1
    pred = raw_output[0] if raw_output.ndim == 3 and raw_output.shape[0] == 1 else raw_output
    if pred.ndim != 2 or channels not in pred.shape:
        raise ValueError(
            f"output shape {raw_output.shape} does not match {channels} channels (4 + classes)"
        )
    if pred.shape[0] == channels:
        pred = pred.T

    pred = pred[np.isfinite(pred).all(axis=1)].astype(np.float64)
    class_ids = pred[:, 4:].argmax(axis=1)
    confidences = pred[:, 4:].max(axis=1)
    keep = confidences >= conf_threshold
    pred, class_ids, confidences = pred[keep], class_ids[keep], confidences[keep]

    center, half_size = pred[:, :2], pred[:, 2:4] / 2
    boxes = np.concatenate((center - half_size, center + half_size), axis=1)
    boxes = (boxes - np.tile((letterbox.pad_x, letterbox.pad_y), 2)) / letterbox.scale
    boxes = boxes.clip(0.0, np.tile((letterbox.orig_width, letterbox.orig_height), 2))
    keep = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)  # also drops anchors with w or h <= 0
    boxes, class_ids, confidences = boxes[keep], class_ids[keep], confidences[keep]

    detections = []
    # Per class, so overlapping zones never hide each other; classes without a name are dropped.
    for class_id in sorted(class_names):
        indices = np.flatnonzero(class_ids == class_id)
        for i in indices[nms_xyxy(boxes[indices], confidences[indices], iou_threshold)]:
            x1, y1, x2, y2 = boxes[i].tolist()
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_names[class_id],
                    confidence=float(confidences[i]),
                    bbox_xyxy=(x1, y1, x2, y2),
                    frame_width=letterbox.orig_width,
                    frame_height=letterbox.orig_height,
                )
            )
    return sorted(detections, key=lambda det: -det.confidence)  # stable: ties stay by class_id
