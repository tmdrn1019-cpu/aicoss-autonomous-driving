import csv
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from autocar_delivery.dataset import (
    DatasetReport,
    DrivingSessionRecorder,
    ManifestRow,
    balance_steering_samples,
    build_flipped_manifest,
    format_report,
    inspect_manifest,
    merge_manifests,
    read_manifest_rows,
)
from autocar_delivery.preprocessing import flip_frame_and_steering
from autocar_delivery.types import ControlCommand, Frame

COLUMNS = ["image_path", "steering", "throttle", "timestamp_s", "session_id"]


def random_image(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (12, 16, 3), dtype=np.uint8)


def frame(index: int = 0, image: np.ndarray | None = None) -> Frame:
    return Frame(random_image(index) if image is None else image, 10.0 + index, index)


def decode(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def read_csv(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.reader(file))


def snapshot(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def record_session(root: Path, session_id: str, steerings=(-0.5, 0.0, 0.5)) -> Path:
    with DrivingSessionRecorder(root, session_id, image_ext=".png") as recorder:
        for i, steering in enumerate(steerings):
            assert recorder.record(frame(i), ControlCommand(steering, 0.3))
    return recorder.manifest_path


@pytest.fixture
def raw(tmp_path) -> Path:
    return tmp_path / "주행 데이터"  # non-ASCII on purpose: cv2.imwrite fails here on Windows


# --- recorder ---


def test_recorder_writes_frames_and_manifest(raw):
    with DrivingSessionRecorder(raw, "트랙_01", image_ext=".png") as recorder:
        assert recorder.record(frame(0), ControlCommand(-0.25, 0.3, timestamp_s=99.0))
        assert recorder.record(frame(1), ControlCommand(np.float32(0.5), np.float64(0.4)))
        # Rows must reach the file while recording, not only on close.
        assert len(read_csv(recorder.manifest_path)) == 3
    assert (recorder.seen_count, recorder.recorded_count) == (2, 2)
    assert recorder.session_dir == raw / "트랙_01"
    assert read_csv(recorder.session_dir / "manifest.csv") == [
        COLUMNS,
        ["frames/000000.png", "-0.25", "0.3", "10.0", "트랙_01"],
        ["frames/000001.png", "0.5", "0.4", "11.0", "트랙_01"],
    ]
    for i in range(2):
        saved = decode(recorder.session_dir / "frames" / f"{i:06d}.png")
        np.testing.assert_array_equal(saved, random_image(i))


def test_rgb_frames_are_saved_with_true_colors(raw):
    bgr = random_image()
    with DrivingSessionRecorder(raw, "rgb", input_color_order="RGB", image_ext=".png") as recorder:
        recorder.record(frame(image=bgr[:, :, ::-1]), ControlCommand(0.0, 0.3))
    np.testing.assert_array_equal(decode(recorder.session_dir / "frames/000000.png"), bgr)


def test_default_jpeg_uses_configured_quality(raw):
    sizes = []
    for quality in (10, 95):
        with DrivingSessionRecorder(raw, f"q{quality}", jpeg_quality=quality) as recorder:
            recorder.record(frame(), ControlCommand(0.0, 0.3))
        path = recorder.session_dir / "frames/000000.jpg"
        assert decode(path).shape == (12, 16, 3)
        sizes.append(path.stat().st_size)
    assert sizes[0] < sizes[1]


def test_record_every_n_keeps_first_of_each_group(raw):
    with DrivingSessionRecorder(raw, "s", record_every_n=3) as recorder:
        kept = [recorder.record(frame(i), ControlCommand(0.0, 0.3)) for i in range(7)]
    assert kept == [True, False, False, True, False, False, True]
    assert (recorder.seen_count, recorder.recorded_count) == (7, 3)
    names = [path.name for path in sorted((recorder.session_dir / "frames").iterdir())]
    assert names == ["000000.jpg", "000001.jpg", "000002.jpg"]


def test_skip_stopped(raw):
    commands = [
        ControlCommand(0.0, 0.3),
        ControlCommand(0.0, 0.1),
        ControlCommand(0.0, 0.0),
        ControlCommand(0.0, 0.3, brake=True),
    ]
    with DrivingSessionRecorder(
        raw, "skip", skip_stopped=True, min_throttle_to_record=0.1
    ) as recorder:
        assert [recorder.record(frame(), cmd) for cmd in commands] == [True, False, False, False]
    with DrivingSessionRecorder(raw, "keep") as recorder:
        assert all(recorder.record(frame(), cmd) for cmd in commands)


@pytest.mark.parametrize(
    "session_id",
    ["", " ", ".", "..", "../escape", "a/b", "a\\b", "/abs", "C:escape", "trailing.", " padded"],
)
def test_unsafe_session_id_is_rejected(raw, session_id):
    with pytest.raises(ValueError, match="session_id"):
        DrivingSessionRecorder(raw, session_id)
    assert not raw.exists()


@pytest.mark.parametrize(
    "option",
    [
        {"input_color_order": "GBR"},
        {"image_ext": ".bmp"},
        {"jpeg_quality": 0},
        {"jpeg_quality": 101},
        {"record_every_n": 0},
        {"min_throttle_to_record": math.nan},
    ],
)
def test_invalid_recorder_option_is_rejected(raw, option):
    with pytest.raises(ValueError, match=next(iter(option))):
        DrivingSessionRecorder(raw, "s", **option)
    assert not raw.exists()


def test_existing_session_is_never_overwritten(raw):
    session_dir = record_session(raw, "s").parent
    before = snapshot(raw)
    with pytest.raises(FileExistsError):
        DrivingSessionRecorder(raw, "s")
    assert snapshot(raw) == before

    # Frames without a manifest are still raw data.
    (session_dir / "manifest.csv").unlink()
    with pytest.raises(FileExistsError):
        DrivingSessionRecorder(raw, "s")


def test_empty_session_directory_can_be_used(raw):
    (raw / "s").mkdir(parents=True)
    assert len(read_csv(record_session(raw, "s"))) == 4


def test_closed_recorder_rejects_frames(raw):
    recorder = DrivingSessionRecorder(raw, "s")
    recorder.close()
    recorder.close()
    with pytest.raises(RuntimeError, match="closed"):
        recorder.record(frame(), ControlCommand(0.0, 0.3))


@pytest.mark.parametrize(
    ("bad_frame", "command"),
    [
        (frame(), ControlCommand(math.nan, 0.3)),
        (frame(), ControlCommand(0.0, math.inf)),
        (replace(frame(), timestamp_s=math.nan), ControlCommand(0.0, 0.3)),
        (frame(image=np.zeros((12, 16), np.uint8)), ControlCommand(0.0, 0.3)),
        (frame(image=np.zeros((12, 16, 4), np.uint8)), ControlCommand(0.0, 0.3)),
        (frame(image=np.zeros((0, 16, 3), np.uint8)), ControlCommand(0.0, 0.3)),
        (frame(image=np.zeros((12, 16, 3), np.float32)), ControlCommand(0.0, 0.3)),
        (Frame(None, 0.0, 0), ControlCommand(0.0, 0.3)),
    ],
)
def test_invalid_record_input_is_rejected_and_not_saved(raw, bad_frame, command):
    with DrivingSessionRecorder(raw, "s") as recorder:
        with pytest.raises(ValueError):
            recorder.record(bad_frame, command)
        assert (recorder.seen_count, recorder.recorded_count) == (0, 0)
        assert not any((recorder.session_dir / "frames").iterdir())
        assert recorder.record(frame(), ControlCommand(0.0, 0.3))


def test_outputs_load_in_e2e_dataset(raw, tmp_path):
    from autocar_delivery.e2e.dataset import load_driving_manifest

    first, second = record_session(raw, "a"), record_session(raw, "b", (0.1,))
    samples = load_driving_manifest(first)
    assert [(s.steering, s.throttle) for s in samples] == [(-0.5, 0.3), (0.0, 0.3), (0.5, 0.3)]
    np.testing.assert_array_equal(decode(samples[1].image_path), random_image(1))

    merged = merge_manifests([first, second], tmp_path / "merged" / "all.csv")
    assert len(load_driving_manifest(merged)) == 4
    flipped = build_flipped_manifest(merged, tmp_path / "flipped")
    assert len(load_driving_manifest(flipped)) == 8


# --- inspector ---


def write_manifest(path: Path, rows, header=COLUMNS, encoding="utf-8") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding=encoding) as file:
        csv.writer(file).writerows([header, *rows])
    return path


def test_read_manifest_rows_with_optional_columns_bom_and_missing_images(tmp_path):
    full = write_manifest(
        tmp_path / "full.csv",
        [["a.png", 0.1, 0.2, 5.5, "s1"], ["b.png", 0, 0, "", ""]],
        encoding="utf-8-sig",
    )
    assert read_manifest_rows(full) == [
        ManifestRow(tmp_path / "a.png", 0.1, 0.2, 5.5, "s1"),
        ManifestRow(tmp_path / "b.png", 0.0, 0.0, None, ""),
    ]
    minimal = write_manifest(tmp_path / "min.csv", [["a.png", 0.1, 0.2]], COLUMNS[:3])
    assert read_manifest_rows(minimal, data_root=tmp_path / "root") == [
        ManifestRow(tmp_path / "root" / "a.png", 0.1, 0.2)
    ]


@pytest.mark.parametrize(
    ("header", "row", "match"),
    [
        (COLUMNS[:2], ["a.png", 0], "throttle"),
        (COLUMNS, ["a.png", "nan", 0, 0, "s"], "line 2"),
        (COLUMNS, ["a.png", 0, "inf", 0, "s"], "line 2"),
        (COLUMNS, ["a.png", 0, 0, "nan", "s"], "line 2"),
        (COLUMNS, ["a.png", "left", 0, 0, "s"], "line 2"),
        (COLUMNS, ["a.png", 0], "line 2"),
    ],
)
def test_read_manifest_rows_rejects_invalid_rows(tmp_path, header, row, match):
    with pytest.raises(ValueError, match=match):
        read_manifest_rows(write_manifest(tmp_path / "m.csv", [row], header))


def test_inspect_manifest_statistics(tmp_path):
    (tmp_path / "ok.png").write_bytes(b"x")
    first = write_manifest(
        tmp_path / "1.csv",
        [
            ["ok.png", -1.5, 0.2, 0, "s1"],
            ["ok.png", -0.05, 0.4, 1, "s1"],
            ["gone.png", 0.05, -0.1, 2, "s1"],
        ],
    )
    second = write_manifest(tmp_path / "2.csv", [["ok.png", 0.5, 1.5, 0, "s2"]])
    report = inspect_manifest([first, second])
    assert report == DatasetReport(
        total_samples=4,
        session_counts={"s1": 3, "s2": 1},
        steering_min=-1.5,
        steering_max=0.5,
        steering_mean=pytest.approx(-0.25),
        steering_std=pytest.approx(np.std([-1.5, -0.05, 0.05, 0.5])),
        left_count=1,
        straight_count=2,
        right_count=1,
        throttle_min=-0.1,
        throttle_max=1.5,
        throttle_mean=pytest.approx(0.5),
        out_of_range_steering_count=1,
        out_of_range_throttle_count=2,
        missing_image_count=1,
    )
    assert inspect_manifest(second) == inspect_manifest(str(second)) == inspect_manifest([second])

    text = format_report(report)
    for expected in ("4", "25.0%", "50.0%", "s1: 3", "s2: 1", "WARNING", "missing"):
        assert expected in text


def test_format_report_has_no_warning_for_clean_data(raw):
    assert "WARNING" not in format_report(inspect_manifest(record_session(raw, "s")))


def test_inspect_manifest_rejects_empty_input_and_negative_eps(tmp_path, raw):
    with pytest.raises(ValueError, match="no samples"):
        inspect_manifest(write_manifest(tmp_path / "empty.csv", []))
    with pytest.raises(ValueError, match="no samples"):
        inspect_manifest([])
    with pytest.raises(ValueError, match="straight_eps"):
        inspect_manifest(record_session(raw, "s"), straight_eps=-0.1)


def test_merge_manifests_writes_working_relative_paths(raw, tmp_path):
    sources = [record_session(raw, "a", (0.1, 0.2)), record_session(raw, "b", (0.3,))]
    before = snapshot(raw)
    output = merge_manifests(sources, tmp_path / "merged" / "all.csv")
    assert output == tmp_path / "merged" / "all.csv"
    assert read_csv(output) == [
        COLUMNS,
        ["../주행 데이터/a/frames/000000.png", "0.1", "0.3", "10.0", "a"],
        ["../주행 데이터/a/frames/000001.png", "0.2", "0.3", "11.0", "a"],
        ["../주행 데이터/b/frames/000000.png", "0.3", "0.3", "10.0", "b"],
    ]
    assert all(row.image_path.is_file() for row in read_manifest_rows(output))
    assert snapshot(raw) == before


def test_merge_manifests_missing_image(raw, tmp_path):
    source = record_session(raw, "a")
    (source.parent / "frames/000001.png").unlink()
    output = tmp_path / "all.csv"
    with pytest.raises(FileNotFoundError, match="000001.png"):
        merge_manifests([source], output)
    assert not output.exists()
    assert len(read_manifest_rows(merge_manifests([source], output, verify_images=False))) == 3


def test_merge_manifests_rejects_no_input_and_existing_output(raw, tmp_path):
    with pytest.raises(ValueError, match="csv_paths"):
        merge_manifests([], tmp_path / "all.csv")
    source = record_session(raw, "a")
    before = snapshot(raw)
    with pytest.raises(FileExistsError):
        merge_manifests([source], source)
    assert snapshot(raw) == before


def test_merge_manifests_uses_absolute_path_across_drives(raw, tmp_path, monkeypatch):
    def other_drive(*args):
        raise ValueError("path is on mount 'C:', start on mount 'D:'")

    source = record_session(raw, "a", (0.1,))
    monkeypatch.setattr(os.path, "relpath", other_drive)
    output = merge_manifests([source], tmp_path / "all.csv")
    expected = (source.parent / "frames/000000.png").absolute().as_posix()
    assert read_csv(output)[1][0] == expected


# --- augmentation ---


@pytest.mark.parametrize("include_originals", [True, False])
def test_build_flipped_manifest(raw, tmp_path, include_originals):
    source = merge_manifests(
        [record_session(raw, "a", (-0.5, 0.0)), record_session(raw, "b", (0.25,))],
        tmp_path / "all.csv",
    )
    before = snapshot(raw) | {source: source.read_bytes()}
    output_dir = tmp_path / "증강"
    output = build_flipped_manifest(source, output_dir, include_originals=include_originals)
    assert output == output_dir / "manifest.csv"
    assert snapshot(raw) | {source: source.read_bytes()} == before
    assert len(list((output_dir / "frames").iterdir())) == 3

    originals, rows = read_manifest_rows(source), read_manifest_rows(output)
    if include_originals:
        kept, rows = rows[::2], rows[1::2]
        assert [replace(r, image_path=r.image_path.resolve()) for r in kept] == [
            replace(r, image_path=r.image_path.resolve()) for r in originals
        ]
    assert len(rows) == 3
    for i, (original, flipped) in enumerate(zip(originals, rows)):
        assert flipped.image_path == output_dir / "frames" / f"flip_{i:06d}.png"
        image, steering = flip_frame_and_steering(decode(original.image_path), original.steering)
        np.testing.assert_array_equal(decode(flipped.image_path), image)
        assert flipped == replace(original, image_path=flipped.image_path, steering=steering)


def test_build_flipped_manifest_never_writes_into_existing_data(raw, tmp_path):
    source = record_session(raw, "a")
    renamed = source.rename(source.with_name("renamed.csv"))
    before = snapshot(raw)
    with pytest.raises(FileExistsError):
        build_flipped_manifest(renamed, renamed.parent)
    assert snapshot(raw) == before


def test_build_flipped_manifest_rejects_bad_input_before_writing(raw, tmp_path):
    source, output_dir = record_session(raw, "a"), tmp_path / "out"
    with pytest.raises(ValueError, match="image_ext"):
        build_flipped_manifest(source, output_dir, image_ext=".bmp")
    (source.parent / "frames/000002.png").unlink()
    with pytest.raises(FileNotFoundError, match="000002.png"):
        build_flipped_manifest(source, output_dir)
    assert not output_dir.exists()


def test_build_flipped_manifest_reports_corrupt_image(raw, tmp_path):
    source = record_session(raw, "a")
    for content in (b"", b"not an image"):
        (source.parent / "frames/000001.png").write_bytes(content)
        output_dir = tmp_path / f"out{len(content)}"
        with pytest.raises(ValueError, match="000001.png"):
            build_flipped_manifest(source, output_dir)
        assert not (output_dir / "manifest.csv").exists()


def rows_with(*steerings: float) -> list[ManifestRow]:
    return [ManifestRow(Path(f"{i}.png"), s, 0.3) for i, s in enumerate(steerings)]


def test_balance_caps_straight_ratio_deterministically():
    rows = rows_with(*[0.0, 0.05, -0.05, 0.01] * 10, 0.5, -0.5, 0.06, -0.06)
    result = balance_steering_samples(rows, max_straight_ratio=0.5)
    straight = [row for row in result if abs(row.steering) <= 0.05]
    assert (len(result), len(straight)) == (8, 4)
    assert result[-4:] == rows[-4:]
    assert result == [row for row in rows if row in result]  # original order
    assert balance_steering_samples(rows, max_straight_ratio=0.5) == result
    assert balance_steering_samples(rows, max_straight_ratio=0.5, seed=1) != result


def test_balance_reaches_exact_ratio_despite_float_rounding():
    # 0.6 * 2 / (1 - 0.6) is just below 3 in floating point; 3 of 5 is exactly 0.6.
    result = balance_steering_samples(rows_with(0.5, -0.5, *[0.0] * 9), max_straight_ratio=0.6)
    assert len(result) == 5


@pytest.mark.parametrize(
    ("steerings", "ratio"),
    [((0.0, 0.5), 0.5), ((0.0,) * 5, 0.1), ((0.5, 0.5), 0.1), ((0.0, 0.0, 0.5), 1.0), ((), 0.5)],
)
def test_balance_returns_rows_unchanged_when_nothing_to_drop(steerings, ratio):
    rows = rows_with(*steerings)
    assert balance_steering_samples(rows, max_straight_ratio=ratio) == rows


@pytest.mark.parametrize(
    "option",
    [{"straight_eps": -0.1}, {"max_straight_ratio": 0.0}, {"max_straight_ratio": 1.1}],
)
def test_balance_rejects_invalid_options(option):
    with pytest.raises(ValueError, match=next(iter(option))):
        balance_steering_samples(rows_with(0.0), **option)


# --- packaging ---


def test_dataset_package_does_not_import_torch():
    code = "import sys, autocar_delivery.dataset; sys.exit('torch' in sys.modules)"
    src = Path(__file__).parents[1] / "src"
    result = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(src)})
    assert result.returncode == 0
