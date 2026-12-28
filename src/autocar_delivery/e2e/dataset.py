"""CSV-manifest driving dataset using the same preprocessing as inference."""

import csv
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from autocar_delivery.config import E2EPreprocessConfig
from autocar_delivery.e2e.augment import (
    AugmentConfig,
    apply_image_augmentations,
    jitter_roi_config,
)
from autocar_delivery.preprocessing import flip_frame_and_steering, preprocess_e2e_frame

MANIFEST_COLUMNS = ("image_path", "steering", "throttle")


@dataclass(frozen=True)
class DrivingSample:
    image_path: Path
    steering: float  # logical coordinates, before steering_sign
    throttle: float
    session_id: str | None = None


def load_driving_manifest(
    csv_path: str | Path, data_root: str | Path | None = None
) -> list[DrivingSample]:
    """Load and validate a manifest; relative image paths resolve against data_root or its folder."""
    csv_path = Path(csv_path)
    root = csv_path.parent if data_root is None else Path(data_root)
    samples = []
    # utf-8-sig also accepts the BOM that Excel writes.
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = [name for name in MANIFEST_COLUMNS if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{csv_path}: missing columns {missing}")
        for row in reader:
            where = f"{csv_path} line {reader.line_num}"
            try:
                steering, throttle = float(row["steering"]), float(row["throttle"])
            except (TypeError, ValueError) as exc:  # TypeError: short row, value is None
                raise ValueError(f"{where}: steering and throttle must be numbers") from exc
            if not (math.isfinite(steering) and math.isfinite(throttle)):
                raise ValueError(f"{where}: steering and throttle must be finite")
            image_path = root / (row["image_path"] or "")
            if not image_path.is_file():
                raise FileNotFoundError(f"{where}: image not found: {image_path}")
            session_id = (row.get("session_id") or "").strip() or None
            samples.append(DrivingSample(image_path, steering, throttle, session_id))
    return samples


def _read_image(path: Path) -> np.ndarray:
    # Not cv2.imread: on Windows it cannot open non-ASCII paths, such as this repo's folder.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


class E2EDrivingDataset(Dataset):
    """Yields (CHW float32 image, [steering, throttle]) pairs.

    Image files decode to BGR, so keep input_color_order="BGR" whatever the live camera uses.
    """

    def __init__(
        self,
        samples: Sequence[DrivingSample],
        preprocess_cfg: E2EPreprocessConfig,
        input_color_order: str = "BGR",
        horizontal_flip_prob: float = 0.0,
        rng: random.Random | None = None,
        augment_cfg: AugmentConfig | None = None,
    ) -> None:
        self.samples = samples
        self.preprocess_cfg = preprocess_cfg
        self.input_color_order = input_color_order
        self.horizontal_flip_prob = horizontal_flip_prob
        self.rng = rng or random.Random()
        self.augment_cfg = augment_cfg

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        image, steering = _read_image(sample.image_path), sample.steering
        if self.horizontal_flip_prob > 0 and self.rng.random() < self.horizontal_flip_prob:
            image, steering = flip_frame_and_steering(image, steering)
        preprocess_cfg = self.preprocess_cfg
        if self.augment_cfg is not None and self.augment_cfg.enabled:
            image = apply_image_augmentations(image, self.augment_cfg, self.rng)
            preprocess_cfg = jitter_roi_config(
                preprocess_cfg, self.augment_cfg.roi_vertical_jitter_ratio, self.rng
            )
        chw = preprocess_e2e_frame(image, preprocess_cfg, input_color_order=self.input_color_order)
        target = torch.tensor([steering, sample.throttle], dtype=torch.float32)
        return torch.from_numpy(chw), target
