from pathlib import Path
from typing import Any

import pytest
import yaml

from autocar_delivery.config import load_config

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"


@pytest.fixture
def raw() -> dict[str, Any]:
    return yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))


def load_raw(tmp_path: Path, raw: Any):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_config(path)


def test_default_config_loads():
    cfg = load_config(str(DEFAULT_CONFIG))
    assert (cfg.camera.width, cfg.camera.height, cfg.camera.fps) == (640, 480, 30)
    assert cfg.camera.color_order == "BGR"
    assert cfg.e2e_preprocess.mean == (0.485, 0.456, 0.406)
    assert cfg.e2e_preprocess.target_color_order == "RGB"
    assert cfg.control_limits.throttle_max == 0.6
    assert cfg.control_limits.steering_sign == 1
    assert cfg.mission.required_deliveries == 3
    assert cfg.mission.zone_bottom_y_ratio_threshold == 0.75


@pytest.mark.parametrize(
    ("section", "changes"),
    [
        *[("camera", {key: 0}) for key in ("width", "height", "fps", "frame_timeout_s")],
        ("camera", {"color_order": "GBR"}),
        ("camera", {"width": "640"}),
        ("camera", {"width": 640.5}),
        ("camera", {"width": True}),
        ("camera", {"frame_timeout_s": float("nan")}),
        ("camera", {"frame_timeout_s": float("inf")}),
        ("e2e_preprocess", {"input_width": 0}),
        ("e2e_preprocess", {"input_height": -1}),
        ("e2e_preprocess", {"target_color_order": "rgb"}),
        ("e2e_preprocess", {"roi_top_ratio": 1.0}),
        ("e2e_preprocess", {"roi_top_ratio": -0.1}),
        ("e2e_preprocess", {"roi_bottom_ratio": 1.1}),
        ("e2e_preprocess", {"roi_left_ratio": 0.6, "roi_right_ratio": 0.5}),
        ("e2e_preprocess", {"roi_left_ratio": -0.1}),
        ("e2e_preprocess", {"roi_right_ratio": 1.1}),
        ("e2e_preprocess", {"mean": [0.5, 0.5]}),
        ("e2e_preprocess", {"mean": 0.5}),
        ("e2e_preprocess", {"std": [0.2, 0.2]}),
        ("e2e_preprocess", {"std": [0.2, 0.0, 0.2]}),
        ("e2e_preprocess", {"std": [0.2, -0.1, 0.2]}),
        ("control_limits", {"steering_min": 1.0}),
        ("control_limits", {"throttle_min": 0.7}),
        ("control_limits", {"throttle_max": float("nan")}),
        ("control_limits", {"steering_sign": 0}),
        ("control_limits", {"steering_sign": 2}),
        *[
            ("mission", {key: 0})
            for key in (
                "required_deliveries",
                "confirm_frames",
                "stop_duration_s",
                "retrigger_cooldown_s",
                "min_confidence",
                "zone_bottom_y_ratio_threshold",
            )
        ],
        ("mission", {"min_confidence": 1.1}),
        ("mission", {"zone_bottom_y_ratio_threshold": 1.1}),
        ("mission", {"delivery_class_id": 0}),
        ("mission", {"pickup_class_name": 1}),
        ("mission", {"unknown_key": 1}),
    ],
)
def test_invalid_values_are_rejected(tmp_path, raw, section, changes):
    raw[section].update(changes)
    with pytest.raises(ValueError, match=section):
        load_raw(tmp_path, raw)


def test_equal_throttle_bounds_are_allowed(tmp_path, raw):
    raw["control_limits"].update(throttle_min=0.0, throttle_max=0.0)
    assert load_raw(tmp_path, raw).control_limits.throttle_max == 0.0


@pytest.mark.parametrize("section", ["camera", "e2e_preprocess", "control_limits", "mission"])
def test_missing_section_and_every_missing_key_are_rejected(tmp_path, raw, section):
    for key in list(raw[section]):
        value = raw[section].pop(key)
        with pytest.raises(ValueError, match=key):
            load_raw(tmp_path, raw)
        raw[section][key] = value
    del raw[section]
    with pytest.raises(ValueError, match=section):
        load_raw(tmp_path, raw)


def test_unknown_section_is_rejected(tmp_path, raw):
    raw["extra"] = {}
    with pytest.raises(ValueError, match="extra"):
        load_raw(tmp_path, raw)


@pytest.mark.parametrize("root", [None, [], "text"])
def test_non_mapping_root_is_rejected(tmp_path, root):
    with pytest.raises(ValueError, match="mapping"):
        load_raw(tmp_path, root)


def test_non_mapping_section_is_rejected(tmp_path, raw):
    raw["camera"] = None
    with pytest.raises(ValueError, match="camera"):
        load_raw(tmp_path, raw)


def test_malformed_yaml_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("camera: [", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML"):
        load_config(path)
