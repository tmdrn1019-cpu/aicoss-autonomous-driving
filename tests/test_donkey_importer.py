import csv
import io
import json
import math
import tarfile
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from autocar_delivery.dataset import (
    DonkeyCatalog,
    DonkeySourceSpec,
    ManifestRow,
    build_pretrain_dataset,
    extract_archive_safely,
    format_report,
    inspect_manifest,
    load_donkey_catalog,
    parse_donkey_tub,
    read_manifest_rows,
    save_steering_sign_sheet,
)
from autocar_delivery.dataset.donkey import download_file, main
from autocar_delivery.dataset.recorder import write_image

CATALOG_PATH = Path(__file__).parents[1] / "configs" / "pretrain_datasets.yaml"
URL = "https://example.invalid/tub.tar.gz"


def solid(color=(40, 80, 120)) -> np.ndarray:
    return np.full((12, 16, 3), color, dtype=np.uint8)


def v4_record(index: int, angle=0.1, throttle=0.5, **extra) -> dict:
    return {
        "_index": index,
        "_timestamp_ms": 1000 * index + 500,
        "cam/image_array": f"{index}_cam_image_array_.jpg",
        "user/angle": angle,
        "user/throttle": throttle,
        **extra,
    }


def write_v4_tub(root: Path, records: list[dict], deleted=(), catalog="catalog_0.catalog") -> Path:
    """Write a tub with the five-line manifest.json that Donkey Car v4 produces."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    for record in records:
        write_image(root / "images" / f"{record['_index']}_cam_image_array_.jpg", solid())
    (root / catalog).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    manifest = [
        ["cam/image_array", "user/angle", "user/throttle"],
        ["image_array", "float", "float"],
        {},
        {"created_at": 1.0, "sessions": {}},
        {"paths": [catalog], "current_index": len(records), "deleted_indexes": list(deleted)},
    ]
    (root / "manifest.json").write_text("\n".join(map(json.dumps, manifest)), encoding="utf-8")
    return root


def steering_tub(root: Path, steerings) -> Path:
    return write_v4_tub(root, [v4_record(i, angle) for i, angle in enumerate(steerings)])


def names(rows: list[ManifestRow]) -> list[int]:
    return [int(row.image_path.name.split("_")[0]) for row in rows]


def make_archive(path: Path, source_dir: Path) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        tar.add(source_dir, arcname=source_dir.name)
    return path


# --- catalog ---


def test_committed_catalog():
    catalog = load_donkey_catalog(CATALOG_PATH)
    val = [source.name for source in catalog.sources if source.split_hint == "val"]
    assert (len(catalog.sources), val) == (11, ["ucsd_morn", "jordan_valley_hk"])
    assert catalog.max_frames_per_train_session == 4000
    for source in catalog.sources:
        assert source.url.startswith("https://") and source.url.endswith(".tar.gz")
        assert (source.format, source.min_throttle, source.invert_steering) == ("auto", 0.05, False)


def write_catalog(tmp_path: Path, data) -> Path:
    path = tmp_path / "catalog.yaml"
    path.write_text(data if isinstance(data, str) else yaml.safe_dump(data), encoding="utf-8")
    return path


def test_catalog_defaults_apply_unless_a_source_overrides_them(tmp_path):
    path = write_catalog(
        tmp_path,
        {
            "defaults": {"min_throttle": 0.2, "invert_steering": True},
            "sources": [
                {"name": "a", "url": URL},
                {"name": "b", "url": URL, "min_throttle": 0, "invert_steering": False},
                {"name": "c", "url": URL, "format": "tub_v3", "split_hint": "val"},
            ],
        },
    )
    assert load_donkey_catalog(path) == DonkeyCatalog(
        sources=(
            DonkeySourceSpec("a", URL, invert_steering=True, min_throttle=0.2),
            DonkeySourceSpec("b", URL, invert_steering=False, min_throttle=0.0),
            DonkeySourceSpec("c", URL, "tub_v3", "val", invert_steering=True, min_throttle=0.2),
        ),
        max_frames_per_train_session=None,
    )


SOURCE = {"name": "a", "url": URL}


@pytest.mark.parametrize(
    "data",
    [
        "sources: [",
        [],
        {},
        {"sources": []},
        {"sources": None},
        {"sources": ["a"]},
        {"sources": [SOURCE], "extra": 1},
        {"sources": [SOURCE], "defaults": []},
        {"sources": [SOURCE], "defaults": {"typo": 1}},
        {"sources": [SOURCE], "defaults": {"name": "x"}},
        *[
            {"sources": [SOURCE], "defaults": {"max_frames_per_train_session": bad}}
            for bad in (0, 1.5, True, "10")
        ],
        {"sources": [{"name": "a"}]},
        {"sources": [{"url": URL}]},
        {"sources": [SOURCE, SOURCE]},
        {"sources": [SOURCE, {"name": "A", "url": URL}]},  # one folder on Windows and macOS
        *[
            {"sources": [{**SOURCE, "name": bad}]}
            for bad in ("", " ", "..", "../a", "a/b", "a\\b", "C:a", "a.", 1)
        ],
        *[
            {"sources": [{**SOURCE, **changes}]}
            for changes in (
                {"typo": 1},
                {"url": 1},
                {"format": "tub_v5"},
                {"split_hint": "test"},
                {"invert_steering": "false"},  # a truthy string must not flip the labels
                {"min_throttle": math.nan},
                {"min_throttle": "0.1"},
                {"min_throttle": True},
            )
        ],
    ],
)
def test_invalid_catalogs_are_rejected(tmp_path, data):
    with pytest.raises(ValueError):
        load_donkey_catalog(write_catalog(tmp_path, data))


# --- download and extraction ---


def test_download_writes_once_and_reuses_the_file(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"data")
    dest = tmp_path / "new" / "dest.bin"
    assert download_file(source.as_uri(), dest) == dest
    source.unlink()
    assert download_file(source.as_uri(), dest).read_bytes() == b"data"
    assert [path.name for path in dest.parent.iterdir()] == ["dest.bin"]


def test_truncated_download_is_not_cached(tmp_path, monkeypatch):
    def urlopen(url, timeout):
        response = io.BytesIO(b"only part")
        response.headers = {"Content-Length": "1000"}
        return response

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(OSError, match="incomplete"):
        download_file(URL, tmp_path / "dest.bin")
    assert not (tmp_path / "dest.bin").exists()


def test_extracts_nested_archive(tmp_path):
    tub = steering_tub(tmp_path / "wrap" / "tub", [0.1])
    archive = make_archive(tmp_path / "a.tar.gz", tub.parent)
    dest = tmp_path / "out"
    assert extract_archive_safely(archive, dest) == dest
    extracted = dest / "wrap" / "tub"
    assert (extracted / "manifest.json").read_bytes() == (tub / "manifest.json").read_bytes()
    assert len(list((extracted / "images").iterdir())) == 1


@pytest.mark.parametrize(
    ("name", "member_type"),
    [
        ("../escape.txt", tarfile.REGTYPE),
        ("tub/../../escape.txt", tarfile.REGTYPE),
        ("/etc/passwd", tarfile.REGTYPE),
        ("link", tarfile.SYMTYPE),
        ("link", tarfile.LNKTYPE),
        ("pipe", tarfile.FIFOTYPE),
        ("device", tarfile.CHRTYPE),
    ],
)
def test_unsafe_archive_is_rejected_before_extracting_anything(tmp_path, name, member_type):
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        good = tarfile.TarInfo("good.txt")
        good.size = 4
        tar.addfile(good, io.BytesIO(b"good"))
        evil = tarfile.TarInfo(name)
        evil.type, evil.linkname = member_type, "good.txt"
        tar.addfile(evil, io.BytesIO())
    with pytest.raises(ValueError, match="unsafe"):
        extract_archive_safely(archive, tmp_path / "out")
    assert [path.name for path in tmp_path.rglob("*") if path.is_file()] == ["evil.tar.gz"]


def test_absolute_member_is_rejected_even_inside_the_destination(tmp_path):
    archive = tmp_path / "evil.tar.gz"
    inside = "/" + (tmp_path / "out" / "x.txt").resolve().as_posix().split("/", 1)[1]
    with tarfile.open(archive, "w:gz") as tar:
        tar.addfile(tarfile.TarInfo(inside), io.BytesIO())
    with pytest.raises(ValueError, match="unsafe"):
        extract_archive_safely(archive, tmp_path / "out")


# --- Tub v4 ---


def test_v4_keeps_only_valid_records(tmp_path):
    records = [
        v4_record(0, 0.25, 0.5),
        v4_record(1),  # deleted
        v4_record(2, throttle=0.04),
        v4_record(3, throttle=-0.5),
        v4_record(4, angle=math.nan),
        v4_record(5, throttle=math.inf),
        v4_record(6, angle=None),
        v4_record(7),  # 0-byte image
        v4_record(8),  # corrupt image
        v4_record(9),  # missing image
        v4_record(10, -3.0, 0.05),
        v4_record(11, 3.0, 7.0, _timestamp_ms=None),
    ]
    del records[6]["user/angle"]
    tub = write_v4_tub(tmp_path / "tub", records, deleted=[1])
    (tub / "images" / "7_cam_image_array_.jpg").write_bytes(b"")
    (tub / "images" / "8_cam_image_array_.jpg").write_bytes(b"not a jpeg")
    (tub / "images" / "9_cam_image_array_.jpg").unlink()
    with (tub / "catalog_0.catalog").open("a", encoding="utf-8") as file:
        # Real public tubs contain "__empty__" records.
        file.write('{"__empty__": true, "_index": 12, "_timestamp_ms": 1}\n[1]\n\n{"_index": 13')

    rows, stats = parse_donkey_tub(tub, "track")
    images = tub.resolve() / "images"
    assert rows == [
        ManifestRow(images / "0_cam_image_array_.jpg", 0.25, 0.5, 0.5, "track"),
        ManifestRow(images / "10_cam_image_array_.jpg", -1.0, 0.05, 10.5, "track"),
        ManifestRow(images / "11_cam_image_array_.jpg", 1.0, 1.0, None, "track"),
    ]
    assert stats == {"raw_valid": 3, "kept": 3, "skipped": 13}


def test_v4_min_throttle_is_configurable(tmp_path):
    records = [v4_record(0, throttle=0.0), v4_record(1, throttle=0.3), v4_record(2, throttle=0.4)]
    tub = write_v4_tub(tmp_path / "tub", records)
    assert names(parse_donkey_tub(tub, "s", min_throttle=0.0)[0]) == [0, 1, 2]
    assert names(parse_donkey_tub(tub, "s", min_throttle=0.4)[0]) == [2]


def test_v4_invert_steering(tmp_path):
    tub = steering_tub(tmp_path / "tub", [-0.5, 0.0, 0.25, 2.0])
    rows, _ = parse_donkey_tub(tub, "s", invert_steering=True)
    assert [row.steering for row in rows] == [0.5, 0.0, -0.25, -1.0]
    assert math.copysign(1.0, rows[1].steering) == 1.0  # 0.0, not -0.0


@pytest.mark.parametrize("with_manifest", [True, False])
def test_v4_reads_catalogs_in_recording_order(tmp_path, with_manifest):
    tub = tmp_path / "tub"
    for i in (0, 2, 10):  # as text, "catalog_10" sorts before "catalog_2"
        write_v4_tub(tub, [v4_record(i)], catalog=f"catalog_{i}.catalog")
    if with_manifest:
        paths = {"paths": [f"catalog_{i}.catalog" for i in (0, 2, 10)]}
        (tub / "manifest.json").write_text(json.dumps(paths), encoding="utf-8")
    else:
        (tub / "manifest.json").unlink()
    assert names(parse_donkey_tub(tub, "s")[0]) == [0, 2, 10]


def test_v4_images_may_be_in_the_tub_root(tmp_path):
    tub = steering_tub(tmp_path / "tub", [0.1])
    image = tub / "images" / "0_cam_image_array_.jpg"
    image.rename(tub / image.name)
    assert parse_donkey_tub(tub, "s")[0][0].image_path == tub.resolve() / image.name


@pytest.mark.parametrize("wrap", ["a", "a/b", "a/b/c"])
def test_finds_a_wrapped_tub(tmp_path, wrap):
    steering_tub(tmp_path / wrap, [0.1, 0.2])
    assert names(parse_donkey_tub(tmp_path, "s")[0]) == [0, 1]


@pytest.mark.parametrize(
    ("max_frames", "expected"),
    [(4, [0, 3, 6, 9]), (1, [0]), (2, [0, 9]), (10, list(range(10))), (99, list(range(10)))],
)
def test_max_frames_picks_evenly_spaced_rows(tmp_path, max_frames, expected):
    tub = steering_tub(tmp_path / "tub", [0.1] * 10)
    rows, stats = parse_donkey_tub(tub, "s", max_frames=max_frames)
    assert names(rows) == expected
    assert stats == {"raw_valid": 10, "kept": len(expected), "skipped": 0}


@pytest.mark.parametrize("absolute", [True, False])
def test_records_cannot_reference_files_outside_the_tub(tmp_path, absolute):
    outside = tmp_path / "outside.jpg"
    write_image(outside, solid())
    record = v4_record(0) | {"cam/image_array": str(outside) if absolute else "../../outside.jpg"}
    tub = write_v4_tub(tmp_path / "tub", [record])
    assert parse_donkey_tub(tub, "s") == ([], {"raw_valid": 0, "kept": 0, "skipped": 1})


# --- Tub v2/v3 ---


def write_v3_tub(root: Path, indexes, image_dir: str = ".") -> Path:
    (root / image_dir).mkdir(parents=True)
    for i in indexes:
        name = f"{i}_cam-image_array_.jpg"
        write_image(root / image_dir / name, solid())
        record = {"cam/image_array": name, "user/angle": i / 100, "user/throttle": 0.5}
        record |= {"user/mode": "user", "milliseconds": 1000 * i + 250}
        (root / f"record_{i}.json").write_text(json.dumps(record), encoding="utf-8")
    (root / "meta.json").write_text("{}", encoding="utf-8")
    return root


@pytest.mark.parametrize("image_dir", [".", "images"])
def test_v3_reads_records_in_numeric_order(tmp_path, image_dir):
    tub = write_v3_tub(tmp_path / "wrap" / "tub", [10, 9, 1, 100], image_dir)
    (tub / "record_11.json").write_bytes(b"")  # real public tubs contain 0-byte records
    rows, stats = parse_donkey_tub(tmp_path, "s")
    assert rows == [
        ManifestRow(
            (tub / image_dir / f"{i}_cam-image_array_.jpg").resolve(), i / 100, 0.5, i + 0.25, "s"
        )
        for i in (1, 9, 10, 100)
    ]
    assert stats == {"raw_valid": 4, "kept": 4, "skipped": 1}


def test_requested_format_must_be_present(tmp_path):
    v3 = write_v3_tub(tmp_path / "v3", [1])
    assert len(parse_donkey_tub(v3, "s", fmt="tub_v3")[0]) == 1
    with pytest.raises(ValueError, match="no tub_v4"):
        parse_donkey_tub(v3, "s", fmt="tub_v4")
    with pytest.raises(ValueError, match="fmt"):
        parse_donkey_tub(v3, "s", fmt="v3")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no .*tub"):
        parse_donkey_tub(tmp_path / "empty", "s")


# --- steering sign sheet ---

BLUE, GREEN, RED, GRAY = (255, 0, 0), (0, 255, 0), (0, 0, 255), (128, 128, 128)


def colored_rows(folder: Path, *samples) -> list[ManifestRow]:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (steering, color) in enumerate(samples):
        write_image(folder / f"{i}.png", solid(color))
        rows.append(ManifestRow(folder / f"{i}.png", steering, 0.5, None, "track"))
    return rows


def tile_colors(sheet_path: Path) -> list[list[tuple[int, ...]]]:
    """Decode a sheet and return the color near the bottom of each tile, below the text."""
    sheet = cv2.imdecode(np.fromfile(sheet_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert sheet.shape == (480, 720, 3)
    pixels = sheet[120::160, 120::240].astype(int)
    return [[tuple((pixel + 64) // 128 * 128) for pixel in line] for line in pixels]


def rounded(color) -> tuple[int, ...]:
    return tuple((value + 64) // 128 * 128 for value in color)


def test_sign_sheet_has_left_straight_and_right_columns(tmp_path):
    turning = [(-0.36, BLUE), (0.08, GREEN), (0.36, RED), (0.35, GRAY), (-0.35, GRAY), (0.1, GRAY)]
    rows = colored_rows(tmp_path / "images", *turning * 5)
    path = save_steering_sign_sheet(rows, tmp_path / "주행 데이터" / "verify_sign.jpg")
    assert path == tmp_path / "주행 데이터" / "verify_sign.jpg"
    assert tile_colors(path) == [[rounded(c) for c in (BLUE, GREEN, RED)]] * 3


def test_sign_sheet_falls_back_to_the_most_extreme_samples(tmp_path):
    rows = colored_rows(tmp_path / "images", (0.1, GREEN), (0.3, RED), (-0.2, BLUE))
    colors = tile_colors(save_steering_sign_sheet(rows, tmp_path / "sheet.jpg"))
    assert colors[0] == [rounded(c) for c in (BLUE, GREEN, RED)]
    single = tile_colors(save_steering_sign_sheet(rows[:1], tmp_path / "single.jpg"))
    assert single == [[rounded(GREEN)] * 3, [(0, 0, 0)] * 3, [(0, 0, 0)] * 3]


@pytest.mark.parametrize("session_id", ["track", "a_very_long_session_name" * 3])
def test_sign_sheet_label_fits_the_tile(tmp_path, session_id):
    (row,) = colored_rows(tmp_path / "images", (0.5, GRAY))
    rows = [replace(row, session_id=session_id)]
    path = save_steering_sign_sheet(rows, tmp_path / "sheet.png")
    tile = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)[:160, :240]
    assert tile[:40].max() > 200 and tile[:40].min() < 50  # white text with a black outline
    assert (tile[:, -1] == 128).all()  # nothing runs off the right edge


def test_sign_sheet_needs_samples(tmp_path):
    with pytest.raises(ValueError, match="rows"):
        save_steering_sign_sheet([], tmp_path / "sheet.jpg")


# --- full build ---


@pytest.fixture
def catalog() -> DonkeyCatalog:
    return DonkeyCatalog(
        (
            DonkeySourceSpec("train_a", URL),
            DonkeySourceSpec("train_b", URL, invert_steering=True, min_throttle=0.2),
            DonkeySourceSpec("held_out", URL, split_hint="val"),
        ),
        max_frames_per_train_session=4,
    )


@pytest.fixture
def tubs(tmp_path) -> dict[str, Path]:
    return {
        "train_a": steering_tub(tmp_path / "tubs" / "a", [-0.5] * 10),
        "train_b": write_v4_tub(
            tmp_path / "tubs" / "b", [v4_record(i, 0.75, 0.1 * i) for i in range(5)]
        ),
        "held_out": write_v3_tub(tmp_path / "tubs" / "c", range(10)),
    }


def test_build_writes_manifest_summary_and_sheet(tmp_path, catalog, tubs):
    out = tmp_path / "출력"
    summary = build_pretrain_dataset(catalog, out, local_tub_dirs=tubs)

    with (out / "manifest.csv").open(newline="", encoding="utf-8") as file:
        header = next(csv.reader(file))
    assert header == ["image_path", "steering", "throttle", "timestamp_s", "session_id"]
    report = inspect_manifest(out / "manifest.csv")
    # Only the train sessions are capped to 4 frames.
    assert report.session_counts == {"train_a": 4, "train_b": 3, "held_out": 10}
    assert report.missing_image_count == 0
    steering = {row.session_id: row.steering for row in read_manifest_rows(out / "manifest.csv")}
    assert (steering["train_a"], steering["train_b"]) == (-0.5, -0.75)

    assert summary == {
        "manifest_path": "manifest.csv",
        "val_sessions": ["held_out"],
        "train_sessions": ["train_a", "train_b"],
        "total_samples": 17,
        "per_session": {
            "train_a": {"split_hint": "train", "raw_valid": 10, "kept": 4, "skipped": 0},
            "train_b": {"split_hint": "train", "raw_valid": 3, "kept": 3, "skipped": 2},
            "held_out": {"split_hint": "val", "raw_valid": 10, "kept": 10, "skipped": 0},
        },
        "report": asdict(report),
    }
    assert json.loads((out / "dataset_summary.json").read_text(encoding="utf-8")) == summary
    assert len(tile_colors(out / "verify_sign.jpg")) == 3


def test_build_overwrites_only_when_asked(tmp_path, catalog, tubs):
    out = tmp_path / "out"
    build_pretrain_dataset(catalog, out, only_names=["train_a"], local_tub_dirs=tubs)
    before = (out / "manifest.csv").read_bytes()
    with pytest.raises(FileExistsError):
        build_pretrain_dataset(catalog, out, local_tub_dirs=tubs)
    assert (out / "manifest.csv").read_bytes() == before
    summary = build_pretrain_dataset(catalog, out, overwrite=True, local_tub_dirs=tubs)
    assert summary["total_samples"] == len(read_manifest_rows(out / "manifest.csv")) == 17


def test_failed_rebuild_keeps_the_old_manifest(tmp_path, catalog, tubs):
    out = tmp_path / "out"
    build_pretrain_dataset(catalog, out, local_tub_dirs=tubs)
    before = (out / "manifest.csv").read_bytes()
    stopped = write_v4_tub(tmp_path / "stopped", [v4_record(0, throttle=0.0)])
    with pytest.raises(ValueError, match="no usable"):
        build_pretrain_dataset(
            catalog,
            out,
            only_names=["train_a"],
            overwrite=True,
            local_tub_dirs={"train_a": stopped},
        )
    assert (out / "manifest.csv").read_bytes() == before


def test_build_selects_sources_by_name(tmp_path, catalog, tubs):
    with pytest.raises(ValueError, match="typo"):
        build_pretrain_dataset(catalog, tmp_path / "x", only_names=["typo"], local_tub_dirs=tubs)
    summary = build_pretrain_dataset(
        catalog, tmp_path / "y", only_names=["held_out"], local_tub_dirs=tubs
    )
    assert (summary["train_sessions"], summary["val_sessions"]) == ([], ["held_out"])


def test_sessions_without_usable_frames_are_not_listed(tmp_path, catalog, tubs):
    tubs["train_a"] = write_v4_tub(tmp_path / "stopped", [v4_record(0, throttle=0.0)])
    summary = build_pretrain_dataset(catalog, tmp_path / "out", local_tub_dirs=tubs)
    assert summary["train_sessions"] == ["train_b"]
    assert summary["per_session"]["train_a"]["kept"] == 0


def test_build_downloads_extracts_and_reuses_the_extraction(tmp_path, tubs):
    archive = make_archive(tmp_path / "a.tar.gz", tubs["train_a"])
    catalog = DonkeyCatalog((DonkeySourceSpec("train_a", archive.as_uri()),))
    out, cache = tmp_path / "out", tmp_path / "cache"
    # A half-finished extraction from an interrupted run must not be mistaken for a tub.
    steering_tub(out / "extracted" / "train_a.part", [0.9])
    assert build_pretrain_dataset(catalog, out, cache_dir=cache)["total_samples"] == 10
    assert [path.name for path in (out / "extracted").iterdir()] == ["train_a"]
    archive.unlink()
    for cached in cache.iterdir():
        cached.unlink()
    assert build_pretrain_dataset(catalog, out, overwrite=True)["total_samples"] == 10


def test_cli(tmp_path, tubs, capsys):
    sources = [
        {"name": name, "url": make_archive(tmp_path / f"{name}.tar.gz", tub).as_uri()}
        for name, tub in tubs.items()
    ]
    path = write_catalog(tmp_path, {"sources": sources})
    out = tmp_path / "out"
    args = ["--catalog", str(path), "--output-dir", str(out), "--cache-dir", str(tmp_path / "c")]
    main([*args, "--only", "train_a", "held_out", "--max-frames-per-train-session", "2"])
    output = capsys.readouterr().out
    report = inspect_manifest(out / "manifest.csv")
    assert report.session_counts == {"train_a": 2, "held_out": 2}
    assert format_report(report) in output
    for name in ("manifest.csv", "dataset_summary.json", "verify_sign.jpg"):
        assert str(out / name) in output and (out / name).is_file()
    main([*args, "--overwrite"])
    assert inspect_manifest(out / "manifest.csv").total_samples == 24
