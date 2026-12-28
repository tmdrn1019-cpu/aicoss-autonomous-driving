"""Offline flip augmentation and steering balancing; source data is never modified."""

import random
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from autocar_delivery.dataset.inspector import (
    ManifestRow,
    read_manifest_rows,
    require_images,
    write_manifest_rows,
)
from autocar_delivery.dataset.recorder import create_frames_dir, require_image_ext, write_image
from autocar_delivery.preprocessing import flip_frame_and_steering


def _read_image(path: Path) -> np.ndarray:
    # Not cv2.imread: on Windows it cannot open non-ASCII paths.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


def build_flipped_manifest(
    source_csv: str | Path,
    output_dir: str | Path,
    include_originals: bool = True,
    image_ext: str = ".png",
) -> Path:
    """Write mirrored copies and their manifest into a new or empty output_dir.

    A flipped sample keeps its session_id, so split train/val by session: a per-frame split
    would put near-duplicates on both sides.
    """
    require_image_ext(image_ext)
    rows = read_manifest_rows(source_csv)
    require_images(rows)
    output_dir = Path(output_dir)
    frames_dir = create_frames_dir(output_dir)
    output_rows = []
    for index, row in enumerate(rows):
        image, steering = flip_frame_and_steering(_read_image(row.image_path), row.steering)
        flipped_path = frames_dir / f"flip_{index:06d}{image_ext}"
        write_image(flipped_path, image)
        if include_originals:
            output_rows.append(row)
        output_rows.append(replace(row, image_path=flipped_path, steering=steering))
    # Written last, so an interrupted run never leaves a manifest that looks complete.
    return write_manifest_rows(output_rows, output_dir / "manifest.csv")


def balance_steering_samples(
    rows: Sequence[ManifestRow],
    straight_eps: float = 0.05,
    max_straight_ratio: float = 0.5,
    seed: int = 42,
) -> list[ManifestRow]:
    """Randomly drop straight rows until they are at most max_straight_ratio of the result.

    Keeps order and every turning row; without any turning row, returns all rows.
    """
    if not straight_eps >= 0:
        raise ValueError(f"straight_eps must be >= 0, got {straight_eps}")
    if not 0.0 < max_straight_ratio <= 1.0:
        raise ValueError(f"max_straight_ratio must be in (0, 1], got {max_straight_ratio}")
    straight = [i for i, row in enumerate(rows) if abs(row.steering) <= straight_eps]
    turning_count = len(rows) - len(straight)
    if turning_count == 0 or max_straight_ratio == 1.0:
        return list(rows)
    # The epsilon undoes float rounding, e.g. 0.6 * 2 / (1 - 0.6) = 2.9999999999999996.
    limit = int(max_straight_ratio * turning_count / (1.0 - max_straight_ratio) + 1e-9)
    if len(straight) <= limit:
        return list(rows)
    dropped = set(straight) - set(random.Random(seed).sample(straight, limit))
    return [row for i, row in enumerate(rows) if i not in dropped]
