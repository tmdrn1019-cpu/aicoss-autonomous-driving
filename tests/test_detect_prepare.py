import json
import re
import shlex
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from autocar_delivery.config import MissionConfig
from autocar_delivery.detect import (
    PrepareSummary,
    prepare,
    prepare_yolo_dataset,
    validate_yolo_label_file,
)

REPO = Path(__file__).parents[1]
# IDs and names unlike the defaults, to catch any hard-coded value.
MISSION = MissionConfig(
    required_deliveries=3,
    pickup_class_id=2,
    pickup_class_name="픽업",
    delivery_class_id=0,
    delivery_class_name="배달",
    min_confidence=0.5,
    confirm_frames=3,
    stop_duration_s=3.0,
    retrigger_cooldown_s=5.0,
    zone_bottom_y_ratio_threshold=0.75,
)
PICKUP, DELIVERY = "2 0.5 0.5 0.2 0.1\n", "0 0.25 0.75 0.5 0.5\n"


def add_image(folder: Path, name: str, value: int = 128) -> bytes:
    folder.mkdir(parents=True, exist_ok=True)
    image = np.full((24, 32, 3), value, dtype=np.uint8)
    data = cv2.imencode(Path(name).suffix, image)[1].tobytes()
    (folder / name).write_bytes(data)
    return data


def add_sample(folder: Path, stem: str, label: str | None, labels_dir: Path | None = None) -> None:
    add_image(folder, f"{stem}.jpg")
    if label is not None:
        labels_dir = labels_dir or folder
        labels_dir.mkdir(parents=True, exist_ok=True)
        (labels_dir / f"{stem}.txt").write_text(label, encoding="utf-8")


def add_flat_dataset(folder: Path, count: int = 10) -> Path:
    for i in range(count):
        add_sample(folder, f"구역_{i:02d}", PICKUP if i % 2 else DELIVERY)
    return folder


def files_in(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


def names_in(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


# --- label validation ---


def test_valid_labels_are_parsed(tmp_path):
    path = tmp_path / "라벨.txt"
    path.write_bytes(b"\xef\xbb\xbf2 0.5 0.5 0.2 0.1\r\n\r\n  0\t0 1 1 1e-3  \n\n")
    assert validate_yolo_label_file(path, {0, 2}) == [
        (2, 0.5, 0.5, 0.2, 0.1),
        (0, 0.0, 1.0, 1.0, 0.001),
    ]


def test_empty_label_file_has_no_boxes(tmp_path):
    (tmp_path / "a.txt").write_text("\n", encoding="utf-8")
    assert validate_yolo_label_file(str(tmp_path / "a.txt"), {0, 2}) == []


@pytest.mark.parametrize(
    "line",
    [
        "1 0.5 0.5 0.2 0.1",  # not a mission class
        "-1 0.5 0.5 0.2 0.1",
        "0.5 0.5 0.5 0.2 0.1",
        "0.0 0.5 0.5 0.2 0.1",
        "True 0.5 0.5 0.2 0.1",
        "pickup 0.5 0.5 0.2 0.1",
        "0 0.5 0.5 0.2",
        "0 0.5 0.5 0.2 0.1 0.9",
        "0,0.5,0.5,0.2,0.1",
        "0 x 0.5 0.2 0.1",
        "0 nan 0.5 0.2 0.1",
        "0 0.5 inf 0.2 0.1",
        "0 0.5 0.5 nan 0.1",
        "0 0.5 0.5 0.2 inf",
        "0 -0.01 0.5 0.2 0.1",
        "0 1.01 0.5 0.2 0.1",
        "0 0.5 -0.01 0.2 0.1",
        "0 0.5 1.01 0.2 0.1",
        "0 0.5 0.5 0 0.1",
        "0 0.5 0.5 0.2 0",
        "0 0.5 0.5 -0.2 0.1",
        "0 0.5 0.5 0.2 -0.1",
        "0 0.5 0.5 1.01 0.1",
        "0 0.5 0.5 0.2 1.01",
    ],
)
def test_invalid_label_is_rejected_with_file_and_line(tmp_path, line):
    path = tmp_path / "라벨.txt"
    path.write_text(f"{PICKUP}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 3") as error:
        validate_yolo_label_file(path, {0, 2})
    assert str(path) in str(error.value)


def test_label_that_is_not_utf8_is_rejected_with_file_and_line(tmp_path):
    (tmp_path / "a.txt").write_bytes("픽업 0.5 0.5 0.2 0.1".encode("cp949"))
    with pytest.raises(ValueError, match=r"a\.txt.*line 1"):
        validate_yolo_label_file(tmp_path / "a.txt", {0, 2})


# --- flat input ---


def test_flat_folder_is_split_80_20(tmp_path):
    source = add_flat_dataset(tmp_path / "원본")
    before = files_in(source)
    out = tmp_path / "준비된 데이터"
    summary = prepare_yolo_dataset(source, out, MISSION)

    assert files_in(source) == before
    assert summary == PrepareSummary(
        dataset_yaml_path=out / "data.yaml",
        output_dir=out,
        total_images=10,
        train_images=8,
        val_images=2,
        background_images=0,
        train_class_counts={"픽업": 4, "배달": 4},
        val_class_counts={"픽업": 1, "배달": 1},
        warnings=(),
    )
    copied = []
    for split, count in (("train", 8), ("val", 2)):
        images = names_in(out / "images" / split)
        assert len(images) == count
        assert names_in(out / "labels" / split) == [f"{Path(name).stem}.txt" for name in images]
        for name in images:
            assert (out / "images" / split / name).read_bytes() == before[name]
            label = out / "labels" / split / f"{Path(name).stem}.txt"
            original = before[label.name].decode()
            assert validate_yolo_label_file(label, {0, 2}) == [
                (int(original[0]), *map(float, original.split()[1:]))
            ]
        copied += images
    assert sorted(copied) == sorted(name for name in before if name.endswith(".jpg"))

    assert yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8")) == {
        "path": str(out),
        "train": "images/train",
        "val": "images/val",
        "names": {2: "픽업", 0: "배달"},
    }
    assert json.loads((out / "prepare_summary.json").read_text(encoding="utf-8")) == {
        "dataset_yaml_path": str(out / "data.yaml"),
        "output_dir": str(out),
        "total_images": 10,
        "train_images": 8,
        "val_images": 2,
        "background_images": 0,
        "train_class_counts": {"픽업": 4, "배달": 4},
        "val_class_counts": {"픽업": 1, "배달": 1},
        "warnings": [],
    }


def test_split_depends_only_on_the_seed(tmp_path):
    source = add_flat_dataset(tmp_path / "raw", 20)

    def val_names(name: str, seed: int) -> list[str]:
        prepare_yolo_dataset(source, tmp_path / name, MISSION, seed=seed)
        return names_in(tmp_path / name / "images" / "val")

    assert val_names("a", 1) == val_names("b", 1) != val_names("c", 2)


@pytest.mark.parametrize(
    ("count", "val_ratio", "val_images"), [(2, 0.01, 1), (2, 0.99, 1), (5, 0.9, 4), (20, 0.25, 5)]
)
def test_both_splits_always_get_an_image(tmp_path, count, val_ratio, val_images):
    source = add_flat_dataset(tmp_path / "raw", count)
    summary = prepare_yolo_dataset(source, tmp_path / "out", MISSION, val_ratio)
    assert (summary.train_images, summary.val_images) == (count - val_images, val_images)


@pytest.mark.parametrize("seed", range(20))
def test_rare_class_reaches_both_splits(tmp_path, seed):
    for i in range(20):
        add_sample(tmp_path / "raw", f"{i:02d}", PICKUP if i in (3, 11) else DELIVERY)
    summary = prepare_yolo_dataset(tmp_path / "raw", tmp_path / "out", MISSION, seed=seed)
    assert (summary.train_class_counts["픽업"], summary.val_class_counts["픽업"]) == (1, 1)
    assert (summary.val_images, summary.warnings) == (4, ())


@pytest.mark.parametrize("seed", range(5))
def test_class_with_one_image_stays_in_train_and_warns(tmp_path, seed):
    for i in range(6):
        add_sample(tmp_path / "raw", str(i), PICKUP if i == 3 else DELIVERY)
    summary = prepare_yolo_dataset(tmp_path / "raw", tmp_path / "out", MISSION, seed=seed)
    (warning,) = summary.warnings
    assert "픽업" in warning and "val" in warning


def test_class_without_labels_warns_for_both_splits(tmp_path):
    for i in range(4):
        add_sample(tmp_path / "raw", str(i), DELIVERY * 2)
    summary = prepare_yolo_dataset(tmp_path / "raw", tmp_path / "out", MISSION)
    assert summary.train_class_counts == {"픽업": 0, "배달": 6}
    assert summary.val_class_counts == {"픽업": 0, "배달": 2}
    assert len(summary.warnings) == 2 and all("픽업" in text for text in summary.warnings)
    saved = json.loads((tmp_path / "out" / "prepare_summary.json").read_text(encoding="utf-8"))
    assert saved["warnings"] == list(summary.warnings)


def test_images_without_boxes_are_background(tmp_path):
    source = add_flat_dataset(tmp_path / "raw", 4)
    add_sample(source, "no_file", None)
    add_sample(source, "empty_file", "")
    summary = prepare_yolo_dataset(source, tmp_path / "out", MISSION)
    assert (summary.total_images, summary.background_images) == (6, 2)
    for stem in ("no_file", "empty_file"):
        (label,) = (tmp_path / "out" / "labels").glob(f"*/{stem}.txt")
        assert label.read_bytes() == b""
        assert (tmp_path / "out" / "images" / label.parent.name / f"{stem}.jpg").is_file()


def test_images_and_labels_folders_without_splits(tmp_path):
    source = tmp_path / "raw"
    for i in range(4):
        add_sample(source / "images", str(i), PICKUP, source / "labels")
    summary = prepare_yolo_dataset(source, tmp_path / "out", MISSION)
    assert (summary.total_images, summary.background_images) == (4, 0)


def test_supported_extensions(tmp_path):
    source = tmp_path / "raw"
    names = ["a.jpg", "b.JPEG", "c.png", "d.BMP"]
    for name in names:
        add_image(source, name)
    (source / "classes.txt").write_text("픽업", encoding="utf-8")  # written by labeling tools
    (source / "._a.jpg").write_bytes(b"macOS metadata")
    summary = prepare_yolo_dataset(source, tmp_path / "out", MISSION)
    assert summary.total_images == 4
    assert sorted(path.name for path in (tmp_path / "out" / "images").glob("*/*")) == names


def test_images_with_the_same_stem_keep_their_own_label(tmp_path):
    source = tmp_path / "raw"
    for split in ("train", "val"):
        contents = {
            add_image(source / "images" / split, "a.jpg", 10): "2",
            add_image(source / "images" / split, "a.png", 20): "2",  # shares a.txt
            add_image(source / "images" / split, "A_1.jpg", 30): "0",
        }
        labels = source / "labels" / split
        labels.mkdir(parents=True)
        (labels / "a.txt").write_text(PICKUP, encoding="utf-8")
        (labels / "A_1.txt").write_text(DELIVERY, encoding="utf-8")
    prepare_yolo_dataset(source, tmp_path / "out", MISSION)
    for split in ("train", "val"):
        images = list((tmp_path / "out" / "images" / split).iterdir())
        assert len({path.stem.casefold() for path in images}) == 3
        found = {
            path.read_bytes(): (tmp_path / "out" / "labels" / split / f"{path.stem}.txt")
            .read_text(encoding="utf-8")
            .split()[0]
            for path in images
        }
        assert found == contents


# --- other input layouts ---


def test_existing_split_is_preserved(tmp_path):
    source = tmp_path / "raw"
    for i in range(3):
        add_sample(source / "images" / "train", f"t{i}", PICKUP, source / "labels" / "train")
    add_sample(source / "images" / "train", "t3", DELIVERY)  # label next to the image
    for i in range(3):
        add_sample(source / "images" / "val", f"v{i}", DELIVERY, source / "labels" / "val")
    summary = prepare_yolo_dataset(source, tmp_path / "out", MISSION)
    assert names_in(tmp_path / "out" / "images" / "train") == [f"t{i}.jpg" for i in range(4)]
    assert names_in(tmp_path / "out" / "images" / "val") == [f"v{i}.jpg" for i in range(3)]
    assert summary.train_class_counts == {"픽업": 3, "배달": 1}
    assert summary.val_class_counts == {"픽업": 0, "배달": 3}
    assert len(summary.warnings) == 1


def test_existing_split_needs_images_in_both(tmp_path):
    add_sample(tmp_path / "raw" / "images" / "train", "a", PICKUP)
    (tmp_path / "raw" / "images" / "val").mkdir()
    with pytest.raises(ValueError, match="val"):
        prepare_yolo_dataset(tmp_path / "raw", tmp_path / "out", MISSION)


@pytest.mark.parametrize("split", [True, False])
def test_single_wrapper_folder_is_entered(tmp_path, split):
    root = tmp_path / "raw" / "detect_raw"
    (tmp_path / "raw" / "__MACOSX").mkdir(parents=True)  # macOS adds this to zip files
    if split:
        add_sample(root / "images" / "train", "a", PICKUP, root / "labels" / "train")
        add_sample(root / "images" / "val", "b", PICKUP, root / "labels" / "val")
    else:
        add_flat_dataset(root, 2)
    summary = prepare_yolo_dataset(tmp_path / "raw", tmp_path / "out", MISSION)
    assert (summary.train_images, summary.val_images, summary.background_images) == (1, 1, 0)


# --- rejected input ---


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_unreadable_image_is_rejected_before_writing(tmp_path, content):
    source = add_flat_dataset(tmp_path / "raw")
    (source / "깨진.jpg").write_bytes(content)
    with pytest.raises(ValueError, match="깨진.jpg"):
        prepare_yolo_dataset(source, tmp_path / "out", MISSION)
    assert not (tmp_path / "out").exists()


def test_invalid_label_is_rejected_before_writing(tmp_path):
    source = add_flat_dataset(tmp_path / "raw")
    add_sample(source, "z", "1 0.5 0.5 0.2 0.1")
    with pytest.raises(ValueError, match=r"z\.txt.*line 1"):
        prepare_yolo_dataset(source, tmp_path / "out", MISSION)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("count", [0, 1])
def test_too_few_images_are_rejected(tmp_path, count):
    (tmp_path / "raw").mkdir()
    add_flat_dataset(tmp_path / "raw", count)
    with pytest.raises(ValueError, match="images"):
        prepare_yolo_dataset(tmp_path / "raw", tmp_path / "out", MISSION)


@pytest.mark.parametrize("val_ratio", [0.0, 1.0, -0.1, float("nan")])
def test_invalid_val_ratio_is_rejected(tmp_path, val_ratio):
    source = add_flat_dataset(tmp_path / "raw")
    with pytest.raises(ValueError, match="val_ratio"):
        prepare_yolo_dataset(source, tmp_path / "out", MISSION, val_ratio)


# --- output protection ---


def test_non_empty_output_needs_overwrite(tmp_path):
    source, out = add_flat_dataset(tmp_path / "raw"), tmp_path / "out"
    for split in ("train", "val"):
        add_sample(out / "images" / split, "old", None)
        add_sample(out / "labels" / split, "old", PICKUP)
    (out / "notes.md").write_text("keep", encoding="utf-8")
    before = files_in(out)
    with pytest.raises(FileExistsError):
        prepare_yolo_dataset(source, out, MISSION)
    assert files_in(out) == before

    prepare_yolo_dataset(source, out, MISSION, overwrite=True)
    prepare_yolo_dataset(source, out, MISSION, overwrite=True)
    after = files_in(out)
    assert len(after) == 10 * 2 + 3 and after["notes.md"] == b"keep"
    assert not [name for name in after if "old" in name]


def test_failed_overwrite_keeps_the_existing_output(tmp_path):
    source, out = add_flat_dataset(tmp_path / "raw"), tmp_path / "out"
    prepare_yolo_dataset(source, out, MISSION)
    before = files_in(out)
    (source / "z.jpg").write_bytes(b"")
    with pytest.raises(ValueError):
        prepare_yolo_dataset(source, out, MISSION, overwrite=True)
    assert files_in(out) == before


@pytest.mark.parametrize(
    ("source_name", "output_name"), [("d", "d"), ("d", "d/out"), ("d/images", "d")]
)
def test_output_that_overlaps_the_source_is_rejected(tmp_path, source_name, output_name):
    source = add_flat_dataset(tmp_path / source_name)
    before = files_in(source)
    with pytest.raises(ValueError, match="source_dir"):
        prepare_yolo_dataset(source, tmp_path / output_name, MISSION, overwrite=True)
    assert files_in(source) == before


# --- CLI and notebook ---


def notebook_cells() -> list[str]:
    path = REPO / "notebooks" / "train_detect_colab.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["accelerator"] == "GPU"
    for cell in notebook["cells"]:
        assert cell["cell_type"] == "code"
        assert isinstance(cell["metadata"], dict)
    return ["".join(cell["source"]) for cell in notebook["cells"]]


def notebook_command(cell: str, command: str) -> list[str]:
    return shlex.split(cell.replace("\\\n", " ").split(f"!{command} ")[1].split("\n")[0])


def test_notebook_prepare_command_runs(tmp_path, capsys):
    command = notebook_command(notebook_cells()[1], "python -m autocar_delivery.detect.prepare")
    for i in range(10):
        add_sample(tmp_path / "detect_raw", str(i), "0 0.5 0.5 0.2 0.1")
    args = [
        arg.replace("/content/data", tmp_path.as_posix()).replace("configs/", f"{REPO}/configs/")
        for arg in command
    ]
    prepare.main(args)
    prepare.main(args)  # the cell can be rerun
    captured = capsys.readouterr()
    out = tmp_path / "detect_prepared"
    saved = json.loads((out / "prepare_summary.json").read_text(encoding="utf-8"))
    assert (saved["train_images"], saved["val_images"], len(saved["warnings"])) == (8, 2, 2)
    assert captured.out.count(json.dumps(saved, indent=2, ensure_ascii=False)) == 2
    assert all(captured.err.count(warning) == 2 for warning in saved["warnings"])


def test_cli_does_not_overwrite_by_default(tmp_path):
    source = add_flat_dataset(tmp_path / "raw", 2)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "a").touch()
    config = str(REPO / "configs" / "default.yaml")
    with pytest.raises(FileExistsError):
        prepare.main(
            ["--config", config, "--source-dir", str(source), "--output-dir", str(tmp_path / "out")]
        )


def test_notebook_contents():
    cells = notebook_cells()
    assert len(cells) == 6
    repo_url = "https://github.com/tmdrn1019-cpu/aicoss-autonomous-driving.git"
    assert f'REPO_URL = "{repo_url}"' in cells[0]
    assert "pip install -e . ultralytics onnx onnxruntime" in cells[0]
    assert 'DRIVE_DATASET_ZIP = "/content/drive/MyDrive/autocar3g_day1/detect_raw.zip"' in cells[1]
    assert 'BASE_MODEL = "yolov8n.pt"' in cells[2]
    assert notebook_command(cells[2], "yolo detect train") == [
        "model={BASE_MODEL}", "data=/content/data/detect_prepared/data.yaml", "epochs={EPOCHS}",
        "imgsz={IMGSZ}", "batch={BATCH}", "patience={PATIENCE}",
        "project=/content/runs/detect", "name=zones", "exist_ok=True",
    ]
    assert 'export(format="onnx", imgsz=640, opset=17, simplify=True)' in cells[3]
    assert "OnnxZoneDetector(" in cells[4] and "input_size=(640, 640)" in cells[4]
    assert "/content/drive/MyDrive/autocar3g_detect" in cells[5]
    for name in (
        "best.pt", "best.onnx", "data.yaml", "prepare_summary.json", "results.png",
        "confusion_matrix.png",
    ):
        assert name in cells[5]
    # Any nms argument changes the output layout, which decode_yolo_output cannot detect.
    assert not re.search(r"\bnms\s*=", "\n".join(cells))
    for cell in cells:  # a failing "!" command does not stop a notebook by itself
        assert cell.count("_exit_code == 0") >= len(re.findall(r"^!", cell, re.MULTILINE))
