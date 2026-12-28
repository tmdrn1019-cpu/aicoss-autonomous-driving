"""Shared immutable data contracts between sub-missions."""

from dataclasses import dataclass
from enum import Enum

import numpy as np


class MissionState(str, Enum):
    IDLE = "IDLE"
    DRIVING_TO_PICKUP = "DRIVING_TO_PICKUP"
    STOPPING_PICKUP = "STOPPING_PICKUP"
    PICKUP_WAIT = "PICKUP_WAIT"
    DRIVING_TO_DELIVERY = "DRIVING_TO_DELIVERY"
    STOPPING_DELIVERY = "STOPPING_DELIVERY"
    DELIVERY_WAIT = "DELIVERY_WAIT"
    FREE_RUN = "FREE_RUN"
    FINISHED = "FINISHED"
    ESTOP = "ESTOP"


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # HWC uint8
    timestamp_s: float
    frame_id: int


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    frame_width: int
    frame_height: int

    @property
    def bottom_y_ratio(self) -> float:
        return self.bbox_xyxy[3] / self.frame_height

    @property
    def area_ratio(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0, x2 - x1) * max(0, y2 - y1) / (self.frame_width * self.frame_height)


@dataclass(frozen=True)
class ControlCommand:
    steering: float
    throttle: float
    brake: bool = False
    timestamp_s: float = 0.0
    source: str = "unknown"
