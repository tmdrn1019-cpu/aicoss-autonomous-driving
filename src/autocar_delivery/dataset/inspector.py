"""Reads, summarizes and merges driving manifests."""

import csv
import math
import os
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autocar_delivery.dataset.recorder import MANIFEST_COLUMNS

REQUIRED_COLUMNS = ("image_path", "steering", "throttle")


@dataclass(frozen=True)
class ManifestRow:
    image_path: Path
    steering: float
    throttle: float
    timestamp_s: float | None = None
    session_id: str = ""


@dataclass(frozen=True)
class DatasetReport:
    total_samples: int
    session_counts: dict[str, int]
    steering_min: float
    steering_max: float
    steering_mean: float
    steering_std: float
    left_count: int
    straight_count: int
    right_count: int
    throttle_min: float
    throttle_max: float
    throttle_mean: float
    out_of_range_steering_count: int
    out_of_range_throttle_count: int
    missing_image_count: int


def _parse_finite(value: str | None, where: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:  # TypeError: short row, value is None
        raise ValueError(f"{where}: expected a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    return number


def read_manifest_rows(
    csv_path: str | Path, data_root: str | Path | None = None
) -> list[ManifestRow]:
    """Read a manifest; relative image paths resolve against data_root or its folder.

    Missing image files are not an error here; see inspect_manifest.
    """
    csv_path = Path(csv_path)
    root = csv_path.parent if data_root is None else Path(data_root)
    rows = []
    # utf-8-sig also accepts the BOM that Excel writes.
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = [name for name in REQUIRED_COLUMNS if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{csv_path}: missing columns {missing}")
        for row in reader:
            where = f"{csv_path} line {reader.line_num}"
            timestamp = row.get("timestamp_s")
            rows.append(
                ManifestRow(
                    image_path=root / (row["image_path"] or ""),
                    steering=_parse_finite(row["steering"], where),
                    throttle=_parse_finite(row["throttle"], where),
                    timestamp_s=_parse_finite(timestamp, where) if timestamp else None,
                    session_id=row.get("session_id") or "",
                )
            )
    return rows


def require_images(rows: Iterable[ManifestRow]) -> None:
    for row in rows:
        if not row.image_path.is_file():
            raise FileNotFoundError(f"image not found: {row.image_path}")


def write_manifest_rows(rows: Iterable[ManifestRow], output_csv: str | Path) -> Path:
    """Write rows to a new manifest, with image paths relative to it; never overwrites a file."""
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(MANIFEST_COLUMNS)
        for row in rows:
            try:
                image_path = Path(os.path.relpath(row.image_path, output_csv.parent))
            except ValueError:  # Windows: no relative path between different drives
                image_path = row.image_path.absolute()
            writer.writerow(
                [image_path.as_posix(), row.steering, row.throttle, row.timestamp_s, row.session_id]
            )
    return output_csv


def inspect_manifest(
    csv_paths: str | Path | Sequence[str | Path],
    straight_eps: float = 0.05,
    data_root: str | Path | None = None,
) -> DatasetReport:
    """Summarize one or more manifests; negative steering counts as left."""
    if not straight_eps >= 0:
        raise ValueError(f"straight_eps must be >= 0, got {straight_eps}")
    if isinstance(csv_paths, (str, Path)):
        csv_paths = [csv_paths]
    rows = [row for path in csv_paths for row in read_manifest_rows(path, data_root)]
    if not rows:
        raise ValueError("no samples in the given manifests")
    steering = np.array([row.steering for row in rows])
    throttle = np.array([row.throttle for row in rows])
    return DatasetReport(
        total_samples=len(rows),
        session_counts=dict(Counter(row.session_id for row in rows)),
        steering_min=float(steering.min()),
        steering_max=float(steering.max()),
        steering_mean=float(steering.mean()),
        steering_std=float(steering.std()),
        left_count=int((steering < -straight_eps).sum()),
        straight_count=int((np.abs(steering) <= straight_eps).sum()),
        right_count=int((steering > straight_eps).sum()),
        throttle_min=float(throttle.min()),
        throttle_max=float(throttle.max()),
        throttle_mean=float(throttle.mean()),
        out_of_range_steering_count=int((np.abs(steering) > 1.0).sum()),
        out_of_range_throttle_count=int(((throttle < 0.0) | (throttle > 1.0)).sum()),
        missing_image_count=sum(not row.image_path.is_file() for row in rows),
    )


def format_report(report: DatasetReport) -> str:
    """Format a report as multi-line text."""

    def share(count: int) -> str:
        return f"{count} ({count / report.total_samples:.1%})"

    lines = [
        f"Samples: {report.total_samples}",
        f"Direction: left {share(report.left_count)}, straight {share(report.straight_count)}, "
        f"right {share(report.right_count)}",
        f"Steering: min {report.steering_min:.3f}, max {report.steering_max:.3f}, "
        f"mean {report.steering_mean:.3f}, std {report.steering_std:.3f}",
        f"Throttle: min {report.throttle_min:.3f}, max {report.throttle_max:.3f}, "
        f"mean {report.throttle_mean:.3f}",
    ]
    for count, problem in (
        (report.out_of_range_steering_count, "steering values outside [-1, 1]"),
        (report.out_of_range_throttle_count, "throttle values outside [0, 1]"),
        (report.missing_image_count, "missing images"),
    ):
        if count:
            lines.append(f"WARNING: {count} {problem}")
    lines.append("Sessions:")
    lines += [f"  {name or '(none)'}: {count}" for name, count in report.session_counts.items()]
    return "\n".join(lines)


def merge_manifests(
    csv_paths: Sequence[str | Path], output_csv: str | Path, verify_images: bool = True
) -> Path:
    """Combine manifests into a new one that refers to the original images."""
    if not csv_paths:
        raise ValueError("csv_paths must not be empty")
    rows = [row for path in csv_paths for row in read_manifest_rows(path)]
    if verify_images:
        require_images(rows)
    return write_manifest_rows(rows, output_csv)
