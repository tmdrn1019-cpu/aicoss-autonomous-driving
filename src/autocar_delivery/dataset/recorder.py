"""Records driving frames and commands into a session folder with a CSV manifest."""

import csv
import math
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

from autocar_delivery.config import COLOR_ORDERS
from autocar_delivery.types import ControlCommand, Frame

MANIFEST_COLUMNS = ("image_path", "steering", "throttle", "timestamp_s", "session_id")
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def require_image_ext(image_ext: str) -> None:
    if image_ext not in IMAGE_EXTS:
        raise ValueError(f"image_ext must be one of {IMAGE_EXTS}, got {image_ext!r}")


def create_frames_dir(output_dir: Path) -> Path:
    """Create output_dir/frames; refuses a non-empty output_dir so no data is overwritten."""
    if output_dir.is_dir() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to write into non-empty directory: {output_dir}")
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True)
    return frames_dir


def write_image(path: Path, bgr_image: np.ndarray, jpeg_quality: int = 95) -> None:
    # Not cv2.imwrite: on Windows it cannot write to non-ASCII paths.
    params = [] if path.suffix == ".png" else [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    ok, encoded = cv2.imencode(path.suffix, bgr_image, params)
    if not ok:
        raise ValueError(f"cannot encode image: {path}")
    path.write_bytes(encoded.tobytes())


class DrivingSessionRecorder:
    """Writes one new session: <output_root>/<session_id>/{manifest.csv, frames/}.

    Record logical commands, before steering_sign. record() encodes and writes to disk
    synchronously, so do not call it from a loop that must not block actuation.
    """

    def __init__(
        self,
        output_root: str | Path,
        session_id: str,
        input_color_order: str = "BGR",
        image_ext: str = ".jpg",
        jpeg_quality: int = 95,
        skip_stopped: bool = False,
        min_throttle_to_record: float = 0.0,
        record_every_n: int = 1,
    ) -> None:
        # ":" and trailing dots matter on Windows: "C:x" and "..." would leave output_root.
        if (
            not session_id
            or session_id != session_id.strip().rstrip(".")
            or any(part in session_id for part in ("/", "\\", ":", ".."))
        ):
            raise ValueError(f"session_id must be a single safe folder name, got {session_id!r}")
        if input_color_order not in COLOR_ORDERS:
            raise ValueError(f"input_color_order must be one of {COLOR_ORDERS}")
        require_image_ext(image_ext)
        if not 1 <= jpeg_quality <= 100:
            raise ValueError(f"jpeg_quality must be in [1, 100], got {jpeg_quality}")
        if not math.isfinite(min_throttle_to_record):
            raise ValueError("min_throttle_to_record must be finite")
        if record_every_n < 1:
            raise ValueError(f"record_every_n must be >= 1, got {record_every_n}")

        self._session_id = session_id
        self._input_color_order = input_color_order
        self._image_ext = image_ext
        self._jpeg_quality = jpeg_quality
        self._skip_stopped = skip_stopped
        self._min_throttle_to_record = min_throttle_to_record
        self._record_every_n = record_every_n
        self._seen_count = 0
        self._recorded_count = 0

        self._session_dir = Path(output_root) / session_id
        create_frames_dir(self._session_dir)
        self._file = self.manifest_path.open("x", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(MANIFEST_COLUMNS)
        self._file.flush()

    @property
    def session_dir(self) -> Path:
        return self._session_dir

    @property
    def manifest_path(self) -> Path:
        return self._session_dir / "manifest.csv"

    @property
    def recorded_count(self) -> int:
        return self._recorded_count

    @property
    def seen_count(self) -> int:
        return self._seen_count

    def __enter__(self) -> "DrivingSessionRecorder":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._file.close()

    def record(self, frame: Frame, command: ControlCommand) -> bool:
        """Save one sample; returns False if it was filtered out."""
        if self._file.closed:
            raise RuntimeError("recorder is closed")
        image = frame.image
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or image.size == 0
        ):
            raise ValueError("frame.image must be a non-empty HWC uint8 image with 3 channels")
        # float() also turns NumPy scalars into plain numbers for the CSV.
        steering, throttle = float(command.steering), float(command.throttle)
        timestamp_s = float(frame.timestamp_s)
        if not all(map(math.isfinite, (steering, throttle, timestamp_s))):
            raise ValueError("steering, throttle and timestamp_s must be finite")

        self._seen_count += 1
        if (self._seen_count - 1) % self._record_every_n != 0:
            return False
        if self._skip_stopped and (command.brake or throttle <= self._min_throttle_to_record):
            return False

        if self._input_color_order == "RGB":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        name = f"frames/{self._recorded_count:06d}{self._image_ext}"
        write_image(self._session_dir / name, image, self._jpeg_quality)
        self._writer.writerow([name, steering, throttle, timestamp_s, self._session_id])
        self._file.flush()
        self._recorded_count += 1
        return True
