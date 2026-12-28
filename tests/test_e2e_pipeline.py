import csv
import importlib.util
import random
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from autocar_delivery.config import AppConfig, load_config
from autocar_delivery.e2e import (
    DrivingSample,
    E2EDrivingDataset,
    OnnxE2EPredictor,
    PyTorchE2EPredictor,
    TrainConfig,
    build_e2e_model,
    export_checkpoint_to_onnx,
    load_driving_manifest,
    train_e2e_model,
    verify_onnx_parity,
    verify_preprocess_parity,
)
from autocar_delivery.preprocessing import preprocess_e2e_frame
from autocar_delivery.types import ControlCommand, Frame

HAS_ONNX = importlib.util.find_spec("onnx") is not None
FAST = TrainConfig(epochs=1, batch_size=4)


@pytest.fixture
def app_cfg() -> AppConfig:
    cfg = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
    return replace(
        cfg, e2e_preprocess=replace(cfg.e2e_preprocess, input_width=64, input_height=64)
    )


def random_image(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (48, 64, 3), dtype=np.uint8)


def write_manifest(root: Path, count: int = 8) -> Path:
    # Non-ASCII folder on purpose: cv2.imread cannot open such paths on Windows.
    (root / "주행").mkdir(parents=True)
    path = root / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "steering", "throttle"])
        for i in range(count):
            name = f"주행/{i}.png"
            (root / name).write_bytes(cv2.imencode(".png", random_image(i))[1].tobytes())
            writer.writerow([name, i / count - 0.5, 0.3])
    return path


@pytest.fixture
def manifest(tmp_path) -> Path:
    return write_manifest(tmp_path / "data")


@pytest.fixture
def checkpoint(tmp_path, manifest, app_cfg) -> Path:
    return train_e2e_model(manifest, app_cfg, FAST, tmp_path / "model.pt").checkpoint_path


# --- model ---


@pytest.mark.parametrize("name", ["pilotnet_lite", "resnet18"])
@pytest.mark.parametrize("size", [(64, 64), (48, 96)])
def test_model_output_shape_and_range(name, size):
    model = build_e2e_model(name).eval()
    with torch.inference_mode():
        out = model(torch.randn(3, 3, *size) * 10)
    assert out.shape == (3, 2)
    assert torch.isfinite(out).all()
    assert (out[:, 0].abs() <= 1).all()
    assert ((out[:, 1] >= 0) & (out[:, 1] <= 1)).all()


@pytest.mark.parametrize("name", ["pilotnet_lite", "resnet18"])
def test_steering_is_tanh_and_throttle_is_sigmoid(name):
    model = build_e2e_model(name).eval()
    final_linear = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
    torch.nn.init.zeros_(final_linear.weight)
    with torch.no_grad():
        final_linear.bias.copy_(torch.tensor([-1.0, -1.0]))
        out = model(torch.zeros(1, 3, 64, 64))[0]
    assert out.tolist() == pytest.approx([np.tanh(-1.0), 1 / (1 + np.e)])


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="nope"):
        build_e2e_model("nope")


# --- manifest and dataset ---


def test_manifest_resolves_paths_against_csv_folder_or_data_root(tmp_path, manifest):
    samples = load_driving_manifest(manifest)
    assert len(samples) == 8
    assert samples[0] == DrivingSample(manifest.parent / "주행/0.png", -0.5, 0.3)

    moved = tmp_path / "moved.csv"
    moved.write_bytes(manifest.read_bytes())
    assert load_driving_manifest(moved, data_root=manifest.parent) == samples


def test_manifest_accepts_utf8_bom(manifest):
    manifest.write_text(manifest.read_text(encoding="utf-8"), encoding="utf-8-sig")
    assert len(load_driving_manifest(manifest)) == 8


@pytest.mark.parametrize(
    ("text", "error", "match"),
    [
        ("image_path,steering\n주행/0.png,0\n", ValueError, "throttle"),
        ("", ValueError, "image_path"),
        ("image_path,steering,throttle\n주행/0.png,nan,0\n", ValueError, "line 2"),
        ("image_path,steering,throttle\n주행/0.png,0,inf\n", ValueError, "line 2"),
        ("image_path,steering,throttle\n주행/0.png,left,0\n", ValueError, "line 2"),
        ("image_path,steering,throttle\n주행/0.png,0\n", ValueError, "line 2"),
        ("image_path,steering,throttle\nmissing.png,0,0\n", FileNotFoundError, "missing.png"),
        ("image_path,steering,throttle\n,0,0\n", FileNotFoundError, "line 2"),
    ],
)
def test_invalid_manifest_is_rejected(manifest, text, error, match):
    manifest.write_text(text, encoding="utf-8")
    with pytest.raises(error, match=match):
        load_driving_manifest(manifest)


def test_dataset_matches_inference_preprocessing(manifest, app_cfg):
    dataset = E2EDrivingDataset(load_driving_manifest(manifest), app_cfg.e2e_preprocess)
    assert len(dataset) == 8
    image, target = dataset[3]
    expected = preprocess_e2e_frame(random_image(3), app_cfg.e2e_preprocess, "BGR")
    np.testing.assert_array_equal(image.numpy(), expected)
    assert target.dtype == torch.float32
    assert target.tolist() == pytest.approx([-0.125, 0.3])


def test_dataset_flip_mirrors_pixels_and_negates_steering(manifest, app_cfg):
    samples = load_driving_manifest(manifest)
    dataset = E2EDrivingDataset(samples, app_cfg.e2e_preprocess, horizontal_flip_prob=1.0)
    image, target = dataset[3]
    expected = preprocess_e2e_frame(random_image(3)[:, ::-1], app_cfg.e2e_preprocess, "BGR")
    np.testing.assert_array_equal(image.numpy(), expected)
    assert target.tolist() == pytest.approx([0.125, 0.3])


def test_dataset_flip_probability_uses_given_rng(manifest, app_cfg):
    samples = load_driving_manifest(manifest)
    dataset = E2EDrivingDataset(
        samples, app_cfg.e2e_preprocess, horizontal_flip_prob=0.5, rng=random.Random(0)
    )
    reference = random.Random(0)
    for index, sample in enumerate(samples):
        sign = -1 if reference.random() < 0.5 else 1
        assert dataset[index][1][0].item() == pytest.approx(sign * sample.steering)


def test_dataset_rejects_missing_and_corrupt_images(tmp_path, app_cfg):
    empty, corrupt = tmp_path / "empty.png", tmp_path / "corrupt.png"
    empty.write_bytes(b"")
    corrupt.write_bytes(b"not an image")
    samples = [DrivingSample(p, 0.0, 0.0) for p in (tmp_path / "gone.png", empty, corrupt)]
    dataset = E2EDrivingDataset(samples, app_cfg.e2e_preprocess)
    with pytest.raises(FileNotFoundError):
        dataset[0]
    for index in (1, 2):
        with pytest.raises(ValueError, match="decode"):
            dataset[index]


# --- training ---


def test_train_saves_plain_checkpoint(tmp_path, manifest, app_cfg):
    train_cfg = replace(FAST, epochs=2)
    summary = train_e2e_model(manifest, app_cfg, train_cfg, tmp_path / "runs" / "model.pt")
    assert summary.checkpoint_path == tmp_path / "runs" / "model.pt"
    assert summary.epochs_completed == 2
    assert np.isfinite([summary.final_train_loss, summary.final_val_loss]).all()
    assert summary.best_val_loss <= summary.final_val_loss

    saved = torch.load(summary.checkpoint_path, weights_only=True)
    assert saved["model_name"] == "pilotnet_lite"
    assert saved["camera_color_order"] == "BGR"
    assert saved["train_config"]["epochs"] == 2
    verify_preprocess_parity(saved["preprocess_config"], app_cfg.e2e_preprocess)


def test_training_is_deterministic(tmp_path, manifest, app_cfg):
    first, second = (
        train_e2e_model(manifest, app_cfg, FAST, tmp_path / f"{i}.pt") for i in range(2)
    )
    assert first.final_train_loss == second.final_train_loss
    states = [torch.load(s.checkpoint_path, weights_only=True)["state_dict"] for s in (first, second)]
    assert all(torch.equal(states[0][key], states[1][key]) for key in states[0])


def test_checkpoint_holds_the_best_validation_epoch(tmp_path, manifest, app_cfg, monkeypatch):
    # Validation loss is best at epoch 1 of 3, so the saved weights must equal a 1-epoch run.
    from autocar_delivery.e2e import train

    monkeypatch.setattr(train, "_evaluate", lambda *args, losses=iter([0.1, 0.3, 0.2]): next(losses))
    best = train_e2e_model(manifest, app_cfg, replace(FAST, epochs=3), tmp_path / "best.pt")
    assert (best.best_val_loss, best.final_val_loss) == (0.1, 0.2)
    monkeypatch.setattr(train, "_evaluate", lambda *args: 0.1)
    one = train_e2e_model(manifest, app_cfg, FAST, tmp_path / "one.pt")
    states = [torch.load(s.checkpoint_path, weights_only=True)["state_dict"] for s in (best, one)]
    assert all(torch.equal(states[0][key], states[1][key]) for key in states[0])


@pytest.mark.parametrize(("count", "val_ratio"), [(4, 0.0), (1, 0.5)])
def test_training_without_validation_split(tmp_path, app_cfg, count, val_ratio):
    path = write_manifest(tmp_path / "small", count)
    summary = train_e2e_model(path, app_cfg, replace(FAST, val_ratio=val_ratio), tmp_path / "m.pt")
    assert summary.final_val_loss is None
    assert summary.best_val_loss is None
    assert summary.checkpoint_path.is_file()


@pytest.mark.parametrize(
    "changes", [{"epochs": 0}, {"batch_size": 0}, {"val_ratio": 1.0}, {"val_ratio": -0.1}]
)
def test_invalid_train_config_is_rejected(tmp_path, manifest, app_cfg, changes):
    with pytest.raises(ValueError, match=next(iter(changes))):
        train_e2e_model(manifest, app_cfg, replace(FAST, **changes), tmp_path / "model.pt")


def test_empty_manifest_is_rejected(tmp_path, manifest, app_cfg):
    manifest.write_text("image_path,steering,throttle\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no samples"):
        train_e2e_model(manifest, app_cfg, FAST, tmp_path / "model.pt")


def test_diverged_training_fails_without_checkpoint(tmp_path, manifest, app_cfg):
    with pytest.raises(RuntimeError, match="non-finite"):
        train_e2e_model(
            manifest, app_cfg, replace(FAST, steering_loss_weight=float("nan")), tmp_path / "model.pt"
        )
    assert not (tmp_path / "model.pt").exists()


def test_rgb_camera_does_not_change_how_image_files_are_read(tmp_path, manifest, app_cfg):
    # Decoded files are always BGR; camera.color_order only describes live frames.
    rgb_cfg = replace(app_cfg, camera=replace(app_cfg.camera, color_order="RGB"))
    bgr, rgb = (
        train_e2e_model(manifest, cfg, FAST, tmp_path / f"{cfg.camera.color_order}.pt")
        for cfg in (app_cfg, rgb_cfg)
    )
    assert bgr.final_train_loss == rgb.final_train_loss

    image = random_image(0)
    from_bgr = PyTorchE2EPredictor(bgr.checkpoint_path, app_cfg).predict(Frame(image, 0.0, 0))
    from_rgb = PyTorchE2EPredictor(rgb.checkpoint_path, rgb_cfg).predict(
        Frame(image[:, :, ::-1], 0.0, 0)
    )
    assert from_bgr == from_rgb


# --- inference ---


def test_pytorch_predictor_returns_clamped_command(checkpoint, app_cfg):
    frame = Frame(random_image(0), 12.5, 1)
    cmd = PyTorchE2EPredictor(checkpoint, app_cfg).predict(frame)
    assert (cmd.brake, cmd.timestamp_s, cmd.source) == (False, 12.5, "e2e_pytorch")
    limits = app_cfg.control_limits
    assert limits.steering_min <= cmd.steering <= limits.steering_max
    assert limits.throttle_min <= cmd.throttle <= limits.throttle_max

    # Limits outside the model's range prove the clamp is applied and the sign is not.
    tight = replace(limits, steering_min=2.0, steering_max=3.0, throttle_max=0.0, steering_sign=-1)
    cmd = PyTorchE2EPredictor(checkpoint, replace(app_cfg, control_limits=tight)).predict(frame)
    assert (cmd.steering, cmd.throttle) == (2.0, 0.0)


@pytest.mark.parametrize(
    "changes",
    [
        {"roi_top_ratio": 0.4},
        {"roi_bottom_ratio": 0.9},
        {"roi_left_ratio": 0.1},
        {"roi_right_ratio": 0.9},
        {"input_width": 96},
        {"input_height": 96},
        {"target_color_order": "BGR"},
        {"mean": (0.5, 0.456, 0.406)},
        {"std": (0.229, 0.224, 0.3)},
    ],
)
def test_pytorch_predictor_rejects_preprocess_mismatch(checkpoint, app_cfg, changes):
    runtime = replace(app_cfg, e2e_preprocess=replace(app_cfg.e2e_preprocess, **changes))
    with pytest.raises(ValueError, match=next(iter(changes))):
        PyTorchE2EPredictor(checkpoint, runtime)


def test_preprocess_parity_accepts_lists_and_rejects_missing_fields(app_cfg):
    cfg = app_cfg.e2e_preprocess
    saved = {**vars(cfg), "mean": list(cfg.mean), "roi_top_ratio": cfg.roi_top_ratio + 1e-12}
    verify_preprocess_parity(saved, cfg)
    del saved["std"]
    with pytest.raises(ValueError, match="std"):
        verify_preprocess_parity(saved, cfg)


class FakeSession:
    output = (0.0, 0.0)

    def __init__(self, path, providers):
        self.path, self.providers = path, providers

    def run(self, output_names, inputs):
        FakeSession.last_call = (output_names, inputs)
        return [np.array([self.output], dtype=np.float32)]


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ((0.25, 0.5), ControlCommand(0.25, 0.5, False, 3.0, "e2e_onnx")),
        ((-5.0, 5.0), ControlCommand(-1.0, 0.6, False, 3.0, "e2e_onnx")),
        ((np.nan, 0.5), ControlCommand(0.0, 0.0, True, 3.0, "failsafe_nonfinite")),
    ],
)
def test_onnx_predictor_preprocesses_and_clamps(monkeypatch, app_cfg, output, expected):
    monkeypatch.setattr("onnxruntime.InferenceSession", FakeSession)
    monkeypatch.setattr(FakeSession, "output", output)
    predictor = OnnxE2EPredictor("model.onnx", app_cfg)
    assert predictor.predict(Frame(random_image(1), 3.0, 1)) == expected
    names, inputs = FakeSession.last_call
    assert names == ["control"]
    expected_input = preprocess_e2e_frame(random_image(1), app_cfg.e2e_preprocess, "BGR")
    np.testing.assert_array_equal(inputs["image"], expected_input[None])


def test_onnx_predictor_providers(monkeypatch, app_cfg):
    monkeypatch.setattr("onnxruntime.InferenceSession", FakeSession)
    assert OnnxE2EPredictor("m.onnx", app_cfg)._session.providers == ["CPUExecutionProvider"]
    custom = OnnxE2EPredictor("m.onnx", app_cfg, providers=("TensorrtExecutionProvider",))
    assert custom._session.providers == ["TensorrtExecutionProvider"]


# --- export ---


def test_export_without_onnx_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnx", None)
    with pytest.raises(RuntimeError, match="onnx package is required for ONNX export"):
        export_checkpoint_to_onnx(tmp_path / "unused.pt", tmp_path / "model.onnx")


@pytest.mark.parametrize("output", [(5.0, 5.0), (np.nan, 0.5)])
def test_onnx_parity_check_rejects_different_outputs(monkeypatch, checkpoint, output):
    monkeypatch.setattr("onnxruntime.InferenceSession", FakeSession)
    monkeypatch.setattr(FakeSession, "output", output)
    with pytest.raises(ValueError, match="parity"):
        verify_onnx_parity(checkpoint, "m.onnx", np.zeros((1, 3, 64, 64), dtype=np.float32))


@pytest.mark.skipif(not HAS_ONNX, reason="onnx package not installed")
def test_onnx_export_roundtrip(tmp_path, checkpoint, app_cfg):
    onnx_path = export_checkpoint_to_onnx(checkpoint, tmp_path / "out" / "model.onnx")
    frame = Frame(random_image(0), 1.0, 0)
    sample = preprocess_e2e_frame(frame.image, app_cfg.e2e_preprocess)[None]
    assert verify_onnx_parity(checkpoint, onnx_path, sample) <= 1e-4
    from_torch = PyTorchE2EPredictor(checkpoint, app_cfg).predict(frame)
    from_onnx = OnnxE2EPredictor(onnx_path, app_cfg).predict(frame)
    assert from_onnx.steering == pytest.approx(from_torch.steering, abs=1e-4)
    assert from_onnx.throttle == pytest.approx(from_torch.throttle, abs=1e-4)
