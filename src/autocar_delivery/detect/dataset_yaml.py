"""Ultralytics dataset YAML generated from the mission's class IDs and names."""

from pathlib import Path

import yaml

from autocar_delivery.config import MissionConfig
from autocar_delivery.detect.detector import mission_class_names


def write_yolo_dataset_yaml(
    output_path: str | Path,
    dataset_root: str | Path,
    mission_cfg: MissionConfig,
    train_rel: str = "images/train",
    val_rel: str = "images/val",
) -> Path:
    """Write the YAML, replacing any existing file; split paths are relative to dataset_root.

    Prefer an absolute dataset_root: Ultralytics looks for a relative one in the working
    directory and then in its own datasets folder.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "path": str(dataset_root),
        "train": train_rel,
        "val": val_rel,
        "names": mission_class_names(mission_cfg),
    }
    output_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return output_path
