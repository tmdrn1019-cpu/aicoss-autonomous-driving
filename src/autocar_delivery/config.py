"""Typed, validated application configuration loaded from YAML."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

import yaml

COLOR_ORDERS = ("BGR", "RGB")

T = TypeVar("T")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_positive(cfg: object, *names: str) -> None:
    for name in names:
        value = getattr(cfg, name)
        _require(value > 0, f"{name} must be > 0, got {value}")


@dataclass(frozen=True)
class CameraConfig:
    width: int
    height: int
    fps: int
    color_order: str
    frame_timeout_s: float

    def __post_init__(self) -> None:
        _require_positive(self, "width", "height", "fps", "frame_timeout_s")
        _require(self.color_order in COLOR_ORDERS, f"color_order must be one of {COLOR_ORDERS}")


@dataclass(frozen=True)
class E2EPreprocessConfig:
    roi_top_ratio: float
    roi_bottom_ratio: float
    roi_left_ratio: float
    roi_right_ratio: float
    input_width: int
    input_height: int
    target_color_order: str
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    def __post_init__(self) -> None:
        _require(
            0.0 <= self.roi_top_ratio < self.roi_bottom_ratio <= 1.0,
            "ROI must satisfy 0 <= roi_top_ratio < roi_bottom_ratio <= 1",
        )
        _require(
            0.0 <= self.roi_left_ratio < self.roi_right_ratio <= 1.0,
            "ROI must satisfy 0 <= roi_left_ratio < roi_right_ratio <= 1",
        )
        _require_positive(self, "input_width", "input_height")
        _require(
            self.target_color_order in COLOR_ORDERS,
            f"target_color_order must be one of {COLOR_ORDERS}",
        )
        _require(len(self.mean) == 3, "mean must have length 3")
        _require(len(self.std) == 3, "std must have length 3")
        _require(all(value > 0 for value in self.std), "std values must be > 0")


@dataclass(frozen=True)
class ControlLimitsConfig:
    steering_min: float
    steering_max: float
    throttle_min: float
    throttle_max: float
    steering_sign: int

    def __post_init__(self) -> None:
        _require(self.steering_min < self.steering_max, "steering_min must be < steering_max")
        _require(self.throttle_min <= self.throttle_max, "throttle_min must be <= throttle_max")
        _require(self.steering_sign in (-1, 1), "steering_sign must be 1 or -1")


@dataclass(frozen=True)
class MissionConfig:
    required_deliveries: int
    pickup_class_id: int
    pickup_class_name: str
    delivery_class_id: int
    delivery_class_name: str
    min_confidence: float
    confirm_frames: int
    stop_duration_s: float
    retrigger_cooldown_s: float
    zone_bottom_y_ratio_threshold: float

    def __post_init__(self) -> None:
        _require_positive(
            self,
            "required_deliveries",
            "confirm_frames",
            "stop_duration_s",
            "retrigger_cooldown_s",
        )
        _require(
            self.pickup_class_id != self.delivery_class_id,
            "pickup_class_id and delivery_class_id must differ",
        )
        _require(0.0 < self.min_confidence <= 1.0, "min_confidence must be in (0, 1]")
        _require(
            0.0 < self.zone_bottom_y_ratio_threshold <= 1.0,
            "zone_bottom_y_ratio_threshold must be in (0, 1]",
        )


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig
    e2e_preprocess: E2EPreprocessConfig
    control_limits: ControlLimitsConfig
    mission: MissionConfig


def _check_keys(raw: Any, expected: set[str], where: str) -> None:
    _require(isinstance(raw, dict), f"{where} must be a mapping")
    missing = expected - raw.keys()
    unknown = raw.keys() - expected
    _require(not missing, f"{where}: missing {sorted(missing)}")
    _require(not unknown, f"{where}: unknown {sorted(map(str, unknown))}")


def _parse_float(value: Any, where: str) -> float:
    # bool is an int subclass, so YAML true/false must be excluded explicitly.
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
        f"{where} must be a finite number, got {value!r}",
    )
    return float(value)


def _parse_value(value: Any, expected: Any, where: str) -> Any:
    if expected is float:
        return _parse_float(value, where)
    if expected in (int, str):
        _require(type(value) is expected, f"{where} must be {expected.__name__}, got {value!r}")
        return value
    _require(isinstance(value, list), f"{where} must be a list of numbers, got {value!r}")
    return tuple(_parse_float(item, where) for item in value)


def _parse_section(cls: type[T], raw: Any, section: str) -> T:
    hints = get_type_hints(cls)
    _check_keys(raw, set(hints), section)
    values = {
        key: _parse_value(raw[key], expected, f"{section}.{key}")
        for key, expected in hints.items()
    }
    try:
        return cls(**values)
    except ValueError as exc:
        raise ValueError(f"{section}: {exc}") from exc


def load_config(path: str | Path) -> AppConfig:
    """Load and strictly validate a YAML config; raises ValueError if it is invalid."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {path}: {exc}") from exc
    sections = get_type_hints(AppConfig)
    _check_keys(raw, set(sections), "config root")
    return AppConfig(
        **{name: _parse_section(cls, raw[name], name) for name, cls in sections.items()}
    )
