"""Imports public Donkey Car tubs (v4 and v2/v3) as a standard driving manifest."""

import argparse
import json
import math
import re
import shutil
import tarfile
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, TypeVar

import cv2
import numpy as np
import yaml

from autocar_delivery.dataset.inspector import (
    DatasetReport,
    ManifestRow,
    format_report,
    inspect_manifest,
    write_manifest_rows,
)
from autocar_delivery.dataset.recorder import write_image

FORMATS = ("auto", "tub_v4", "tub_v3")
SPLIT_HINTS = ("train", "val")
MAX_WRAPPER_DEPTH = 3
TILE_WIDTH, TILE_HEIGHT = 240, 160

T = TypeVar("T")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite(value: Any) -> float | None:
    # bool is an int subclass, but never a valid number here.
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


# --- catalog ---


@dataclass(frozen=True)
class DonkeySourceSpec:
    name: str  # also the session_id and the extraction folder name
    url: str
    format: str = "auto"
    split_hint: str = "train"
    invert_steering: bool = False
    min_throttle: float = 0.05

    def __post_init__(self) -> None:
        # ":" and trailing dots matter on Windows: "C:x" and "..." would leave the folder.
        _require(
            isinstance(self.name, str)
            and bool(self.name)
            and self.name == self.name.strip().rstrip(".")
            and not re.search(r"[/\\:]", self.name),
            f"name must be a single safe folder name, got {self.name!r}",
        )
        _require(isinstance(self.url, str), f"{self.name}: url must be text, got {self.url!r}")
        _require(self.format in FORMATS, f"{self.name}: format must be one of {FORMATS}")
        _require(
            self.split_hint in SPLIT_HINTS, f"{self.name}: split_hint must be one of {SPLIT_HINTS}"
        )
        _require(
            isinstance(self.invert_steering, bool), f"{self.name}: invert_steering must be a bool"
        )
        _require(
            _finite(self.min_throttle) is not None,
            f"{self.name}: min_throttle must be a finite number, got {self.min_throttle!r}",
        )


@dataclass(frozen=True)
class DonkeyCatalog:
    sources: tuple[DonkeySourceSpec, ...]
    max_frames_per_train_session: int | None = None

    def __post_init__(self) -> None:
        _require(bool(self.sources), "catalog has no sources")
        # Ignoring case, because names are folder names on Windows and macOS too.
        names = [source.name.casefold() for source in self.sources]
        _require(len(set(names)) == len(names), "source names must be unique, ignoring case")
        limit = self.max_frames_per_train_session
        _require(
            limit is None or (type(limit) is int and limit >= 1),
            f"max_frames_per_train_session must be an integer >= 1, got {limit!r}",
        )


def _check_keys(raw: Any, required: set[str], allowed: set[str], where: str) -> None:
    _require(isinstance(raw, dict), f"{where} must be a mapping")
    missing, unknown = required - raw.keys(), raw.keys() - allowed
    _require(not missing, f"{where}: missing {sorted(missing)}")
    _require(not unknown, f"{where}: unknown {sorted(map(str, unknown))}")


def load_donkey_catalog(yaml_path: str | Path) -> DonkeyCatalog:
    """Load a catalog, applying its defaults to every source; raises ValueError if invalid."""
    try:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {yaml_path}: {exc}") from exc
    _check_keys(raw, {"sources"}, {"defaults", "sources"}, "catalog root")
    required = {"name", "url"}
    known = {field.name for field in fields(DonkeySourceSpec)}
    limit_key = "max_frames_per_train_session"

    defaults = raw.get("defaults", {})
    _check_keys(defaults, set(), known - required | {limit_key}, "defaults")
    source_defaults = {key: value for key, value in defaults.items() if key != limit_key}
    _require(isinstance(raw["sources"], list), "sources must be a list")
    sources = []
    for index, entry in enumerate(raw["sources"]):
        _check_keys(entry, required, known, f"sources[{index}]")
        sources.append(DonkeySourceSpec(**{**source_defaults, **entry}))
    return DonkeyCatalog(tuple(sources), defaults.get(limit_key))


# --- download and extraction ---


def download_file(url: str, dest_path: str | Path, timeout_s: float = 60.0) -> Path:
    """Download to dest_path unless it already has content; never leaves a partial dest_path."""
    dest_path = Path(dest_path)
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return dest_path
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")
    with urllib.request.urlopen(url, timeout=timeout_s) as response, part_path.open("wb") as file:
        shutil.copyfileobj(response, file)
        expected = response.headers.get("Content-Length")
    # A dropped connection can look like a normal end of file, so compare the size.
    size = part_path.stat().st_size
    if size == 0 or (expected is not None and size != int(expected)):
        raise OSError(f"incomplete download of {url}: got {size} of {expected} bytes")
    part_path.replace(dest_path)
    return dest_path


def extract_archive_safely(archive_path: str | Path, dest_dir: str | Path) -> Path:
    """Extract a tar archive; raises ValueError, extracting nothing, if any member is unsafe.

    Only regular files and folders that stay inside dest_dir are allowed.
    """
    dest_dir = Path(dest_dir)
    root = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tar:
        members = tar.getmembers()
        for member in members:
            if (
                not (member.isreg() or member.isdir())
                or member.name.startswith("/")
                or not (root / member.name).resolve().is_relative_to(root)
            ):
                raise ValueError(f"unsafe member in {archive_path}: {member.name!r}")
        dest_dir.mkdir(parents=True, exist_ok=True)
        tar.extractall(dest_dir, members, filter="data")
    return dest_dir


# --- tub parsing ---


def _read_json_lines(path: Path) -> Iterator[Any]:
    """Yield one value per line, None for a blank or malformed line."""
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            try:
                yield json.loads(line)
            except ValueError:
                yield None


def _numbered_files(root: Path, pattern: str) -> list[Path]:
    """Return files like record_12.json in numeric order."""
    numbers = {path: path.stem.rpartition("_")[2] for path in root.glob(pattern)}
    numbered = [path for path, number in numbers.items() if number.isdecimal()]
    return sorted(numbered, key=lambda path: int(numbers[path]))


def _iter_v4_records(root: Path) -> Iterator[Any]:
    deleted: set[int] = set()
    names: list[str] = []
    manifest = root / "manifest.json"
    if manifest.is_file():
        for entry in _read_json_lines(manifest):
            if isinstance(entry, dict):
                deleted.update(entry.get("deleted_indexes") or ())
                names += entry.get("paths") or ()
    # .name keeps paths from a downloaded manifest inside the tub.
    catalogs = [root / Path(name).name for name in names]
    for catalog in catalogs or _numbered_files(root, "catalog_*.catalog"):
        for record in _read_json_lines(catalog):
            is_deleted = isinstance(record, dict) and record.get("_index") in deleted
            yield None if is_deleted else record


def _iter_v3_records(root: Path) -> Iterator[Any]:
    for path in _numbered_files(root, "record_*.json"):
        try:
            yield json.loads(path.read_text(encoding="utf-8"))
        except ValueError:  # public tubs contain 0-byte records
            yield None


# format: (file pattern that identifies a tub, record reader, image folders by priority)
_LAYOUTS: dict[str, tuple[str, Callable[[Path], Iterator[Any]], tuple[str, str]]] = {
    "tub_v4": ("catalog_*.catalog", _iter_v4_records, ("images", ".")),
    "tub_v3": ("record_*.json", _iter_v3_records, (".", "images")),
}


def _find_tub(tub_dir: Path, fmt: str) -> tuple[Path, str]:
    """Return the shallowest tub folder and its format; archives often wrap it in folders."""
    for depth in range(MAX_WRAPPER_DEPTH + 1):
        for name, (pattern, _, _) in _LAYOUTS.items():
            if fmt in ("auto", name):
                roots = sorted({path.parent for path in tub_dir.glob("*/" * depth + pattern)})
                _require(len(roots) <= 1, f"more than one tub in {tub_dir}: {roots}")
                if roots:
                    return roots[0], name
    raise ValueError(f"no {'' if fmt == 'auto' else fmt + ' '}tub found in {tub_dir}")


def _read_image(path: Path) -> np.ndarray:
    # Not cv2.imread: on Windows it cannot open non-ASCII paths.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


def _timestamp_s(record: dict[str, Any]) -> float | None:
    for key in ("_timestamp_ms", "milliseconds"):
        value = _finite(record.get(key))
        if value is not None:
            return value / 1000.0
    return _finite(record.get("timestamp_s"))


def _to_row(
    record: Any,
    image_dirs: Sequence[Path],
    session_id: str,
    min_throttle: float,
    invert_steering: bool,
) -> ManifestRow | None:
    """Convert one record, or return None if it is not usable for training."""
    if not isinstance(record, dict):
        return None
    steering, throttle = _finite(record.get("user/angle")), _finite(record.get("user/throttle"))
    image_name = record.get("cam/image_array")
    if steering is None or throttle is None or not isinstance(image_name, str):
        return None
    if throttle < min_throttle:
        return None
    # .name keeps paths from a downloaded record inside the tub.
    candidates = [folder / Path(image_name).name for folder in image_dirs]
    image_path = next((path for path in candidates if path.is_file()), None)
    if image_path is None:
        return None
    try:
        _read_image(image_path)
    except (OSError, ValueError, cv2.error):
        return None
    if invert_steering:
        steering = -steering
    return ManifestRow(
        image_path=image_path.resolve(),
        steering=0.0 if steering == 0.0 else min(max(steering, -1.0), 1.0),  # no -0.0
        throttle=min(max(throttle, 0.0), 1.0),
        timestamp_s=_timestamp_s(record),
        session_id=session_id,
    )


def _evenly_spaced(items: Sequence[T], max_count: int) -> list[T]:
    if len(items) <= max_count:
        return list(items)
    return [items[i] for i in np.linspace(0, len(items) - 1, max_count).round().astype(int)]


def parse_donkey_tub(
    tub_dir: str | Path,
    session_id: str,
    fmt: str = "auto",
    min_throttle: float = 0.05,
    invert_steering: bool = False,
    max_frames: int | None = None,
) -> tuple[list[ManifestRow], dict[str, int]]:
    """Read the tub in tub_dir (or up to 3 folders below it) in recording order.

    Drops deleted, incomplete, non-finite and slow (throttle < min_throttle) records and those
    without a readable image; "skipped" in the returned stats counts them. max_frames then keeps
    evenly spaced rows.
    """
    _require(fmt in FORMATS, f"fmt must be one of {FORMATS}, got {fmt!r}")
    root, layout = _find_tub(Path(tub_dir), fmt)
    _, iter_records, folders = _LAYOUTS[layout]
    image_dirs = [root / folder for folder in folders]
    valid_rows, skipped = [], 0
    for record in iter_records(root):
        row = _to_row(record, image_dirs, session_id, min_throttle, invert_steering)
        if row is None:
            skipped += 1
        else:
            valid_rows.append(row)
    kept = valid_rows if max_frames is None else _evenly_spaced(valid_rows, max_frames)
    return kept, {"raw_valid": len(valid_rows), "kept": len(kept), "skipped": skipped}


# --- steering sign check ---


def _pick_samples(
    rows: Sequence[ManifestRow],
    in_bucket: Callable[[float], bool],
    sort_key: Callable[[float], float],
) -> list[ManifestRow]:
    bucket = [row for row in rows if in_bucket(row.steering)]
    if len(bucket) < 3:
        bucket = sorted(rows, key=lambda row: sort_key(row.steering))[:3]
    return _evenly_spaced(bucket, 3)


def _draw_tile(row: ManifestRow) -> np.ndarray:
    tile = cv2.resize(_read_image(row.image_path), (TILE_WIDTH, TILE_HEIGHT))
    text = f"{row.session_id} steer={row.steering:+.2f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Shrink long names, so that the steering value is never cut off.
    scale = min(0.45, (TILE_WIDTH - 10) / cv2.getTextSize(text, font, 1.0, 1)[0][0])
    for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(tile, text, (5, 16), font, scale, color, thickness, cv2.LINE_AA)
    return tile


def save_steering_sign_sheet(rows: Sequence[ManifestRow], output_path: str | Path) -> Path:
    """Save a 3x3 sheet with left, straight and right samples in its columns.

    Check by eye that the left column (negative steering) really shows left turns.
    """
    _require(len(rows) > 0, "rows must not be empty")
    columns = (
        _pick_samples(rows, lambda steering: steering < -0.35, lambda steering: steering),
        _pick_samples(rows, lambda steering: abs(steering) <= 0.08, abs),
        _pick_samples(rows, lambda steering: steering > 0.35, lambda steering: -steering),
    )
    sheet = np.zeros((3 * TILE_HEIGHT, 3 * TILE_WIDTH, 3), dtype=np.uint8)
    for column, samples in enumerate(columns):
        for line, row in enumerate(samples):
            y, x = line * TILE_HEIGHT, column * TILE_WIDTH
            sheet[y : y + TILE_HEIGHT, x : x + TILE_WIDTH] = _draw_tile(row)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_image(output_path, sheet)
    return output_path


# --- full build ---


def _fetch_tub(source: DonkeySourceSpec, cache_dir: Path, extracted_dir: Path) -> Path:
    tub_dir = extracted_dir / source.name
    if tub_dir.is_dir() and any(tub_dir.iterdir()):
        return tub_dir
    archive = download_file(source.url, cache_dir / f"{source.name}.tar.gz")
    # Renamed when complete, so an interrupted extraction is never mistaken for a full tub.
    partial_dir = extracted_dir / f"{source.name}.part"
    shutil.rmtree(partial_dir, ignore_errors=True)
    extract_archive_safely(archive, partial_dir)
    return partial_dir.rename(tub_dir)


def build_pretrain_dataset(
    catalog: DonkeyCatalog,
    output_dir: str | Path,
    cache_dir: str | Path | None = None,
    only_names: Sequence[str] | None = None,
    overwrite: bool = False,
    local_tub_dirs: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Build manifest.csv, dataset_summary.json and verify_sign.jpg; returns the summary.

    Sources in local_tub_dirs are read from there instead of being downloaded. Only train
    sessions are capped to catalog.max_frames_per_train_session.
    """
    output_dir = Path(output_dir).resolve()
    manifest_path = output_dir / "manifest.csv"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"manifest already exists: {manifest_path}")
    sources = catalog.sources
    if only_names is not None:
        unknown = set(only_names) - {source.name for source in sources}
        _require(not unknown, f"unknown source names: {sorted(unknown)}")
        sources = tuple(source for source in sources if source.name in only_names)
    cache_dir = output_dir / "archives" if cache_dir is None else Path(cache_dir)
    local_tub_dirs = local_tub_dirs or {}

    all_rows: list[ManifestRow] = []
    per_session: dict[str, dict[str, Any]] = {}
    for source in sources:
        tub_dir = local_tub_dirs.get(source.name)
        if tub_dir is None:
            tub_dir = _fetch_tub(source, cache_dir, output_dir / "extracted")
        rows, stats = parse_donkey_tub(
            tub_dir,
            session_id=source.name,
            fmt=source.format,
            min_throttle=source.min_throttle,
            invert_steering=source.invert_steering,
            max_frames=(
                catalog.max_frames_per_train_session if source.split_hint == "train" else None
            ),
        )
        all_rows += rows
        per_session[source.name] = {"split_hint": source.split_hint, **stats}
    _require(bool(all_rows), "no usable frames in the selected sources")

    manifest_path.unlink(missing_ok=True)  # only reached with overwrite, or if it is absent
    write_manifest_rows(all_rows, manifest_path)
    save_steering_sign_sheet(all_rows, output_dir / "verify_sign.jpg")

    def sessions(split_hint: str) -> list[str]:
        return [
            name
            for name, stats in per_session.items()
            if stats["split_hint"] == split_hint and stats["kept"] > 0
        ]

    summary = {
        "manifest_path": manifest_path.name,
        "val_sessions": sessions("val"),
        "train_sessions": sessions("train"),
        "total_samples": len(all_rows),
        "per_session": per_session,
        "report": asdict(inspect_manifest(manifest_path)),
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m autocar_delivery.dataset.donkey", description=__doc__
    )
    parser.add_argument("--catalog", required=True, help="catalog YAML file")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path, help="default: OUTPUT_DIR/archives")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="use only these sources")
    parser.add_argument(
        "--max-frames-per-train-session", type=int, help="override the catalog's limit"
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing manifest")
    args = parser.parse_args(argv)

    catalog = load_donkey_catalog(args.catalog)
    if args.max_frames_per_train_session is not None:
        catalog = replace(catalog, max_frames_per_train_session=args.max_frames_per_train_session)
    summary = build_pretrain_dataset(
        catalog, args.output_dir, args.cache_dir, only_names=args.only, overwrite=args.overwrite
    )
    print(format_report(DatasetReport(**summary["report"])))
    for name in ("manifest.csv", "dataset_summary.json", "verify_sign.jpg"):
        print(args.output_dir / name)


if __name__ == "__main__":
    main()
