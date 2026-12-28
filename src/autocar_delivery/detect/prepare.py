"""Validates labeled zone images and builds the YOLO training dataset from them."""

import argparse
import json
import random
import shutil
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from autocar_delivery.config import MissionConfig, load_config
from autocar_delivery.detect.dataset_yaml import write_yolo_dataset_yaml
from autocar_delivery.detect.detector import mission_class_names

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
SPLITS = ("train", "val")

Label = tuple[int, float, float, float, float]  # class_id, cx, cy, w, h
Sample = tuple[Path, list[Label]]


@dataclass(frozen=True)
class PrepareSummary:
    dataset_yaml_path: Path
    output_dir: Path
    total_images: int
    train_images: int
    val_images: int
    background_images: int  # images without any box
    train_class_counts: dict[str, int]  # boxes per class name
    val_class_counts: dict[str, int]
    warnings: tuple[str, ...]


def validate_yolo_label_file(label_path: str | Path, allowed_class_ids: set[int]) -> list[Label]:
    """Return the boxes of a YOLO label file; raises ValueError on the first invalid line."""
    # Undecodable bytes are replaced, so that they fail below with their line number.
    text = Path(label_path).read_text(encoding="utf-8-sig", errors="replace")
    labels = []
    for number, line in enumerate(text.splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        where = f"{label_path} line {number}"
        if len(fields) != 5:
            raise ValueError(f"{where}: expected 'class_id cx cy w h', got {line!r}")
        if not fields[0].isdecimal() or int(fields[0]) not in allowed_class_ids:
            raise ValueError(
                f"{where}: class_id must be one of {sorted(allowed_class_ids)}, got {fields[0]!r}"
            )
        try:
            cx, cy, w, h = map(float, fields[1:])
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc
        # NaN and infinity fail these comparisons too.
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(f"{where}: box is not normalized or has no size, got {line!r}")
        labels.append((int(fields[0]), cx, cy, w, h))
    return labels


def _verify_image(path: Path) -> None:
    # Not cv2.imread: on Windows it cannot open non-ASCII paths.
    try:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:  # raised for an empty file
        image = None
    if image is None:
        raise ValueError(f"cannot decode image: {path}")


def _list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    images = [
        path
        for path in folder.iterdir()
        if path.suffix.lower() in IMAGE_EXTS and not path.name.startswith(".") and path.is_file()
    ]
    return sorted(images, key=lambda path: path.name)


def _read_sample(image_path: Path, labels_dir: Path, class_ids: set[int]) -> Sample:
    _verify_image(image_path)
    for folder in (image_path.parent, labels_dir):
        label_path = folder / f"{image_path.stem}.txt"
        if label_path.is_file():
            return image_path, validate_yolo_label_file(label_path, class_ids)
    return image_path, []


def _split_samples(samples: list[Sample], val_ratio: float, seed: int) -> dict[str, list[Sample]]:
    count = len(samples)
    if count < 2:
        raise ValueError(f"need at least 2 images to split into train and val, got {count}")
    val_count = min(max(1, round(count * val_ratio)), count - 1)
    order = list(range(count))
    random.Random(seed).shuffle(order)

    images_by_class: dict[int, list[int]] = {}
    for index in order:
        for class_id in {label[0] for label in samples[index][1]}:
            images_by_class.setdefault(class_id, []).append(index)
    # Rare classes: val gets one image of each class first, and train keeps one of each class.
    first = [indices[0] for _, indices in sorted(images_by_class.items()) if len(indices) > 1]
    last = {indices[-1] for indices in images_by_class.values()}
    queue = first + [index for index in order if index not in last] + order
    val = set(list(dict.fromkeys(queue))[:val_count])
    return {
        "train": [sample for index, sample in enumerate(samples) if index not in val],
        "val": [sample for index, sample in enumerate(samples) if index in val],
    }


def _load_splits(
    source_dir: Path, class_ids: set[int], val_ratio: float, seed: int
) -> dict[str, list[Sample]]:
    folders = [
        path
        for path in source_dir.iterdir()
        if path.is_dir() and path.name != "__MACOSX" and not path.name.startswith(".")
    ]
    # A zip file often holds a single top-level folder.
    for root in (source_dir, *(folders if len(folders) == 1 else [])):
        if all((root / "images" / split).is_dir() for split in SPLITS):
            splits = {
                split: [
                    _read_sample(image, root / "labels" / split, class_ids)
                    for image in _list_images(root / "images" / split)
                ]
                for split in SPLITS
            }
            for split, samples in splits.items():
                if not samples:
                    raise ValueError(f"no images in {root / 'images' / split}")
            return splits
        images = _list_images(root) + _list_images(root / "images")
        if images:
            samples = [_read_sample(image, root / "labels", class_ids) for image in images]
            return _split_samples(samples, val_ratio, seed)
    raise ValueError(
        f"no images found in {source_dir}: expected them there, in images/, "
        "or in images/train and images/val"
    )


def _write_split(samples: list[Sample], images_dir: Path, labels_dir: Path) -> None:
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    used = set()
    for image_path, labels in samples:
        # a.jpg and a.png would share a.txt; ignoring case, because Windows does.
        stem, number = image_path.stem, 0
        while stem.casefold() in used:
            number += 1
            stem = f"{image_path.stem}_{number}"
        used.add(stem.casefold())
        shutil.copyfile(image_path, images_dir / f"{stem}{image_path.suffix}")
        text = "".join(" ".join(map(str, label)) + "\n" for label in labels)
        (labels_dir / f"{stem}.txt").write_text(text, encoding="utf-8")


def prepare_yolo_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    mission_cfg: MissionConfig,
    val_ratio: float = 0.2,
    seed: int = 42,
    overwrite: bool = False,
) -> PrepareSummary:
    """Build output_dir/{images,labels}/{train,val}, data.yaml and prepare_summary.json.

    source_dir, or the only folder in it, holds either images/{train,val}, whose split is kept,
    or unsplit images, there or in images/. Labels are next to the images or in the matching
    labels/ folder; an image without a label file is a background image. Everything is validated
    before anything is written. overwrite replaces only the files named above.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    source_dir, output_dir = Path(source_dir).resolve(), Path(output_dir).resolve()
    if output_dir.is_relative_to(source_dir) or source_dir.is_relative_to(output_dir):
        raise ValueError(f"source_dir and output_dir overlap: {source_dir}, {output_dir}")
    if not overwrite and output_dir.is_dir() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to write into non-empty directory: {output_dir}")

    names = mission_class_names(mission_cfg)
    splits = _load_splits(source_dir, set(names), val_ratio, seed)
    class_counts = {}
    for split, samples in splits.items():
        counts = Counter(label[0] for _, labels in samples for label in labels)
        class_counts[split] = {name: counts[class_id] for class_id, name in names.items()}

    for name in ("images", "labels"):
        if (output_dir / name).exists():  # only reached with overwrite
            shutil.rmtree(output_dir / name)
    for split, samples in splits.items():
        _write_split(samples, output_dir / "images" / split, output_dir / "labels" / split)

    summary = PrepareSummary(
        dataset_yaml_path=write_yolo_dataset_yaml(
            output_dir / "data.yaml", output_dir, mission_cfg, "images/train", "images/val"
        ),
        output_dir=output_dir,
        total_images=len(splits["train"]) + len(splits["val"]),
        train_images=len(splits["train"]),
        val_images=len(splits["val"]),
        background_images=sum(
            not labels for samples in splits.values() for _, labels in samples
        ),
        train_class_counts=class_counts["train"],
        val_class_counts=class_counts["val"],
        warnings=tuple(
            f"class {name!r} has no boxes in {split}"
            for split in SPLITS
            for name, count in class_counts[split].items()
            if count == 0
        ),
    )
    (output_dir / "prepare_summary.json").write_text(
        json.dumps(asdict(summary), indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m autocar_delivery.detect.prepare", description=__doc__
    )
    parser.add_argument("--config", required=True, help="application config YAML file")
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--val-ratio", type=float, default=0.2, help="ignored if already split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing dataset")
    args = parser.parse_args(argv)

    summary = prepare_yolo_dataset(
        args.source_dir,
        args.output_dir,
        load_config(args.config).mission,
        val_ratio=args.val_ratio,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print((summary.output_dir / "prepare_summary.json").read_text(encoding="utf-8"))
    for warning in summary.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)


if __name__ == "__main__":
    main()
