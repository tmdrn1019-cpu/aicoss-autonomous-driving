import csv
import importlib.util
import json
import logging
import math
import random
import shlex
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import yaml

from autocar_delivery.config import AppConfig, load_config
from autocar_delivery.e2e import (
    AugmentConfig,
    DrivingSample,
    E2EDrivingDataset,
    OnnxE2EPredictor,
    PyTorchE2EPredictor,
    TrainConfig,
    apply_image_augmentations,
    build_e2e_model,
    export_checkpoint_to_onnx,
    jitter_roi_config,
    load_driving_manifest,
    load_train_config,
    split_backbone_and_head_params,
    train_e2e_model,
    verify_onnx_parity,
    verify_preprocess_parity,
)
from autocar_delivery.e2e import export, train
from autocar_delivery.preprocessing import flip_frame_and_steering, preprocess_e2e_frame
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


def test_pytorch_predictor_rejects_pretrain_checkpoint_unless_allowed(tmp_path, manifest, app_cfg):
    path = tmp_path / "pre.pt"
    train_e2e_model(manifest, app_cfg, replace(FAST, stage="pretrain"), path)
    with pytest.raises(ValueError, match="pretrain"):
        PyTorchE2EPredictor(path, app_cfg)
    predictor = PyTorchE2EPredictor(path, app_cfg, allow_pretrain=True)
    cmd = predictor.predict(Frame(random_image(0), 1.0, 0))
    assert (cmd.brake, cmd.source) == (False, "e2e_pytorch")


@pytest.mark.parametrize("stage", ["train", "finetune", None])
def test_pytorch_predictor_loads_drivable_checkpoints(tmp_path, manifest, app_cfg, stage):
    path = tmp_path / "m.pt"
    train_e2e_model(manifest, app_cfg, replace(FAST, stage=stage or "train"), path)
    if stage is None:  # legacy checkpoints were saved without a stage
        saved = torch.load(path, weights_only=True)
        del saved["stage"]
        torch.save(saved, path)
    assert not PyTorchE2EPredictor(path, app_cfg).predict(Frame(random_image(0), 1.0, 0)).brake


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


# --- pre-training and fine-tuning ---

REPO = Path(__file__).parents[1]
FULL_AUGMENT = AugmentConfig(0.3, 0.3, 0.3, 0.08, 0.5, 0.03)


def write_session_manifest(root: Path, sessions: dict[str, list[float]]) -> Path:
    """Write a 5-column manifest with one image per (session, steering) pair."""
    root.mkdir(parents=True)
    path = root / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "steering", "throttle", "timestamp_s", "session_id"])
        for session, steerings in sessions.items():
            for i, steering in enumerate(steerings):
                name = f"{session}_{i}.png"
                image = random_image(hash((len(session), i)) % 1000)
                (root / name).write_bytes(cv2.imencode(".png", image)[1].tobytes())
                writer.writerow([name, steering, 0.3, float(i), session])
    return path


@pytest.fixture
def session_manifest(tmp_path) -> Path:
    turns = [-0.6, -0.3, 0.3, 0.6]
    return write_session_manifest(
        tmp_path / "sessions", {"a": turns, "b": turns, "트랙c": turns, "d": turns}
    )


def saved_state(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, weights_only=True)["state_dict"]


def test_pretrained_is_rejected_for_pilotnet_lite():
    with pytest.raises(ValueError, match="only supported for 'resnet18'"):
        build_e2e_model("pilotnet_lite", pretrained=True)


@pytest.mark.parametrize("pretrained", [False, True])
def test_resnet18_requests_imagenet_weights_only_when_asked(monkeypatch, pretrained):
    import torchvision

    requested = []
    real = torchvision.models.resnet18

    def offline_resnet18(weights):
        requested.append(weights)
        return real(weights=None)

    monkeypatch.setattr(torchvision.models, "resnet18", offline_resnet18)
    model = build_e2e_model("resnet18", pretrained=pretrained)
    assert requested == [torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None]
    assert {"fc.0.weight", "fc.0.bias"} <= model.state_dict().keys()


@pytest.mark.parametrize(
    ("name", "head_shapes"),
    [("pilotnet_lite", [(32, 64), (32,), (2, 32), (2,)]), ("resnet18", [(2, 512), (2,)])],
)
def test_backbone_and_head_partition_all_parameters(name, head_shapes):
    model = build_e2e_model(name)
    backbone, head = split_backbone_and_head_params(model)
    assert [tuple(p.shape) for p in head] == head_shapes
    ids = [id(p) for p in backbone + head]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in model.parameters()}


# augmentation


@pytest.mark.parametrize(
    "option",
    [
        {"brightness_delta": -0.1},
        {"contrast_delta": -0.1},
        {"saturation_delta": math.nan},
        {"brightness_delta": math.inf},
        {"hue_delta": 0.51},
        {"hue_delta": -0.1},
        {"blur_prob": 1.1},
        {"roi_vertical_jitter_ratio": 0.5},
        {"roi_vertical_jitter_ratio": -0.1},
    ],
)
def test_invalid_augment_config_is_rejected(option):
    with pytest.raises(ValueError, match=next(iter(option))):
        AugmentConfig(**option)


def test_augment_enabled():
    assert not AugmentConfig().enabled
    for name in vars(AugmentConfig()):
        assert AugmentConfig(**{name: 0.1}).enabled


def test_disabled_image_augmentation_is_an_exact_noop():
    image, rng = random_image(0), random.Random(0)
    state = rng.getstate()
    assert apply_image_augmentations(image, AugmentConfig(), rng) is image
    assert apply_image_augmentations(image, AugmentConfig(roi_vertical_jitter_ratio=0.1), rng) is image
    assert rng.getstate() == state


@pytest.mark.parametrize(
    "cfg",
    [
        AugmentConfig(brightness_delta=0.5),
        AugmentConfig(contrast_delta=0.5),
        AugmentConfig(saturation_delta=0.5),
        AugmentConfig(hue_delta=0.5),
        AugmentConfig(blur_prob=1.0),
        AugmentConfig(5.0, 5.0, 5.0, 0.5, 1.0),
    ],
)
def test_image_augmentation_is_deterministic_and_keeps_shape(cfg):
    image = random_image(0)
    first, second = (
        [apply_image_augmentations(image, cfg, rng) for _ in range(5)]
        for rng in (random.Random(1), random.Random(1))
    )
    np.testing.assert_array_equal(first, second)
    assert all(out.shape == image.shape and out.dtype == np.uint8 for out in first)
    assert not np.array_equal(first[0], first[1]) or cfg.blur_prob == 1.0
    assert not np.array_equal(first[0], image)
    np.testing.assert_array_equal(image, random_image(0))  # input is not modified


def test_brightness_does_not_wrap_around():
    white = np.full((4, 4, 3), 250, np.uint8)
    cfg = AugmentConfig(brightness_delta=0.5)
    values = {int(apply_image_augmentations(white, cfg, random.Random(i)).min()) for i in range(50)}
    assert min(values) >= 124
    assert max(values) == 255


def test_hue_shift_wraps_and_keeps_gray_gray():
    red = np.full((4, 4, 3), (0, 0, 255), np.uint8)
    gray = np.full((4, 4, 3), 90, np.uint8)
    cfg = AugmentConfig(hue_delta=0.05)
    for seed in range(20):
        blue, green, r = apply_image_augmentations(red, cfg, random.Random(seed))[0, 0]
        assert r == 255 and max(blue, green) < 90  # still reddish on both sides of hue 0
        np.testing.assert_array_equal(apply_image_augmentations(gray, cfg, random.Random(seed)), gray)


@pytest.mark.parametrize(
    ("top", "bottom"), [(0.35, 1.0), (0.0, 1.0), (0.0, 0.03), (0.98, 1.0), (0.4, 0.6)]
)
@pytest.mark.parametrize("delta", [0.03, 0.49])
def test_jittered_roi_stays_valid(app_cfg, top, bottom, delta):
    cfg = replace(app_cfg.e2e_preprocess, roi_top_ratio=top, roi_bottom_ratio=bottom)
    rng = random.Random(0)
    results = [jitter_roi_config(cfg, delta, rng) for _ in range(200)]
    for result in results:
        assert 0.0 <= result.roi_top_ratio < result.roi_bottom_ratio <= 1.0
        assert result.roi_bottom_ratio - result.roi_top_ratio >= min(0.05, bottom - top) - 1e-9
        assert abs(result.roi_top_ratio - top) <= delta + 1e-9
        assert replace(result, roi_top_ratio=top, roi_bottom_ratio=bottom) == cfg
    assert len({r.roi_top_ratio for r in results} | {r.roi_bottom_ratio for r in results}) > 10


def test_roi_jitter_moves_both_ways_at_the_default_roi(app_cfg):
    rng = random.Random(0)
    tops = [jitter_roi_config(app_cfg.e2e_preprocess, 0.03, rng).roi_top_ratio for _ in range(50)]
    assert min(tops) < 0.34 and max(tops) > 0.36


def test_zero_roi_jitter_returns_the_same_config(app_cfg):
    assert jitter_roi_config(app_cfg.e2e_preprocess, 0.0, random.Random(0)) is app_cfg.e2e_preprocess


def test_dataset_flips_then_augments_then_jitters_roi(manifest, app_cfg):
    samples, cfg = load_driving_manifest(manifest), app_cfg.e2e_preprocess
    dataset = E2EDrivingDataset(
        samples, cfg, horizontal_flip_prob=1.0, rng=random.Random(3), augment_cfg=FULL_AUGMENT
    )
    image, target = dataset[2]

    rng = random.Random(3)
    rng.random()  # flip decision
    expected, steering = flip_frame_and_steering(random_image(2), samples[2].steering)
    expected = apply_image_augmentations(expected, FULL_AUGMENT, rng)
    expected = preprocess_e2e_frame(expected, jitter_roi_config(cfg, 0.03, rng))
    np.testing.assert_array_equal(image.numpy(), expected)
    assert target[0].item() == pytest.approx(steering)


def test_default_augment_config_changes_nothing(manifest, app_cfg):
    samples = load_driving_manifest(manifest)
    plain, disabled = (
        E2EDrivingDataset(samples, app_cfg.e2e_preprocess, "BGR", 0.5, random.Random(0), augment)
        for augment in (None, AugmentConfig())
    )
    for i in range(len(samples)):
        assert all(torch.equal(a, b) for a, b in zip(plain[i], disabled[i]))


# sessions and balancing


def test_manifest_session_id_is_optional(manifest, session_manifest):
    assert {s.session_id for s in load_driving_manifest(manifest)} == {None}
    assert [s.session_id for s in load_driving_manifest(session_manifest)][::4] == [
        "a", "b", "트랙c", "d",
    ]
    text = session_manifest.read_text(encoding="utf-8")
    session_manifest.write_text(text.replace(",a\n", ",  \n").replace(",b\n", ", b \n"), "utf-8")
    assert [s.session_id for s in load_driving_manifest(session_manifest)][:8:4] == [None, "b"]


@pytest.mark.parametrize(("val_ratio", "held_out"), [(0.01, 1), (0.5, 2), (0.99, 3)])
def test_split_keeps_whole_sessions_on_one_side(session_manifest, val_ratio, held_out):
    samples = load_driving_manifest(session_manifest)
    splits = [
        train._split_samples(list(samples), TrainConfig(val_ratio=val_ratio), random.Random(seed))
        for seed in (0, 0, 1, 2, 3)
    ]
    assert splits[0] == splits[1]
    assert len({split[2] for split in splits}) > 1  # the seed picks the sessions
    for train_samples, val_samples, val_sessions in splits:
        assert len(val_sessions) == held_out
        assert {s.session_id for s in val_samples} == set(val_sessions)
        assert not {s.session_id for s in train_samples} & set(val_sessions)
        assert len(train_samples) + len(val_samples) == len(samples)


def test_explicit_val_sessions_win_over_val_ratio(tmp_path, session_manifest, app_cfg):
    cfg = replace(FAST, val_sessions=("트랙c",), val_ratio=0.0)
    summary = train_e2e_model(session_manifest, app_cfg, cfg, tmp_path / "m.pt")
    assert summary.val_sessions == ("트랙c",)
    assert (summary.train_sample_count, summary.val_sample_count) == (12, 4)
    assert torch.load(tmp_path / "m.pt", weights_only=True)["train_config"]["val_sessions"] == [
        "트랙c"
    ]


@pytest.mark.parametrize(
    ("val_sessions", "match"), [(("a", "typo"), "typo"), (("a", "b", "트랙c", "d"), "training")]
)
def test_bad_val_sessions_are_rejected(tmp_path, session_manifest, app_cfg, val_sessions, match):
    with pytest.raises(ValueError, match=match):
        train_e2e_model(
            session_manifest, app_cfg, replace(FAST, val_sessions=val_sessions), tmp_path / "m.pt"
        )


def test_single_session_falls_back_to_frame_split(tmp_path, app_cfg):
    path = write_session_manifest(tmp_path / "one", {"only": [0.1] * 10})
    summary = train_e2e_model(path, app_cfg, FAST, tmp_path / "m.pt")
    assert (summary.train_sample_count, summary.val_sample_count) == (8, 2)
    assert summary.val_sessions == ()


def test_straight_balancing_applies_to_training_split_only(tmp_path, app_cfg):
    frames = [0.0] * 8 + [0.5, -0.5]
    path = write_session_manifest(tmp_path / "s", {"tr": frames, "va": frames})
    cfg = replace(FAST, val_sessions=("va",), max_train_straight_ratio=0.5)
    summary = train_e2e_model(path, app_cfg, cfg, tmp_path / "m.pt")
    assert (summary.train_sample_count, summary.val_sample_count) == (4, 10)
    wide = replace(cfg, straight_eps=0.6)  # everything counts as straight, so nothing is dropped
    assert train_e2e_model(path, app_cfg, wide, tmp_path / "w.pt").train_sample_count == 10


# training options


@pytest.mark.parametrize(
    "changes",
    [
        {"freeze_backbone_epochs": -1},
        {"backbone_lr_scale": 0.0},
        {"weight_decay": -0.1},
        {"early_stopping_patience": -1},
        {"num_workers": -1},
        {"max_train_straight_ratio": 0.0},
        {"max_train_straight_ratio": 1.1},
        {"backbone_lr_scale": math.nan},
    ],
)
def test_invalid_training_option_is_rejected(tmp_path, manifest, app_cfg, changes):
    with pytest.raises(ValueError, match=next(iter(changes))):
        train_e2e_model(manifest, app_cfg, replace(FAST, **changes), tmp_path / "m.pt")


def test_freeze_backbone_then_unfreeze(tmp_path, manifest, checkpoint, app_cfg):
    cfg = replace(FAST, init_checkpoint=str(checkpoint), freeze_backbone_epochs=1, val_ratio=0.0)
    states = [saved_state(checkpoint)]
    for epochs in (1, 2):
        path = tmp_path / f"{epochs}.pt"
        train_e2e_model(manifest, app_cfg, replace(cfg, epochs=epochs), path)
        states.append(saved_state(path))
    start, frozen, unfrozen = states
    names = [name for name, _ in build_e2e_model().named_parameters()]
    head = [name for name in names if name.startswith(("layers.6.", "layers.9."))]
    assert len(head) == 4
    for name in names:
        assert torch.equal(start[name], frozen[name]) == (name not in head)
        assert not torch.equal(frozen[name], unfrozen[name])


def test_freezing_a_random_backbone_warns(tmp_path, manifest, app_cfg, caplog):
    train_e2e_model(manifest, app_cfg, replace(FAST, freeze_backbone_epochs=1), tmp_path / "m.pt")
    assert "init_checkpoint" in caplog.text


@pytest.mark.parametrize(
    ("changes", "kind", "lrs"),
    [
        ({}, torch.optim.Adam, [1e-3]),
        ({"backbone_lr_scale": 0.1}, torch.optim.Adam, [1e-4, 1e-3]),
        ({"weight_decay": 0.01}, torch.optim.AdamW, [1e-3, 1e-3]),
        ({"weight_decay": 0.01, "backbone_lr_scale": 0.3}, torch.optim.AdamW, [3e-4, 1e-3]),
    ],
)
def test_optimizer_param_groups(changes, kind, lrs):
    model = build_e2e_model()
    optimizer = train._build_optimizer(model, replace(FAST, **changes))
    assert type(optimizer) is kind
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(lrs)
    assert all(g["weight_decay"] == changes.get("weight_decay", 0) for g in optimizer.param_groups)
    params = [p for group in optimizer.param_groups for p in group["params"]]
    assert len(params) == len(list(model.parameters()))


def test_cosine_lr_scales_both_groups(tmp_path, manifest, app_cfg, monkeypatch):
    lrs, real = [], train._train_epoch

    def spy(model, loader, optimizer, cfg):
        lrs.append([group["lr"] for group in optimizer.param_groups])
        return real(model, loader, optimizer, cfg)

    monkeypatch.setattr(train, "_train_epoch", spy)
    cfg = replace(FAST, epochs=2, use_cosine_lr=True, weight_decay=0.01, backbone_lr_scale=0.1)
    train_e2e_model(manifest, app_cfg, cfg, tmp_path / "m.pt")
    np.testing.assert_allclose(lrs, [[1e-4, 1e-3], [5e-5, 5e-4]])


@pytest.mark.parametrize(
    ("patience", "epochs_completed", "best"), [(0, 5, 0.05), (2, 3, 0.1), (3, 5, 0.05)]
)
def test_early_stopping(tmp_path, manifest, app_cfg, monkeypatch, patience, epochs_completed, best):
    losses = iter([0.1, 0.1, 0.2, 0.05, 0.3])
    monkeypatch.setattr(train, "_evaluate", lambda *args: next(losses))
    cfg = replace(FAST, epochs=5, early_stopping_patience=patience)
    summary = train_e2e_model(manifest, app_cfg, cfg, tmp_path / "m.pt")
    assert (summary.epochs_completed, summary.best_val_loss) == (epochs_completed, best)


def test_steering_metrics_describe_the_saved_weights(tmp_path, session_manifest, app_cfg):
    cfg = replace(FAST, epochs=3, val_sessions=("a", "d"), augment=FULL_AUGMENT)
    summary = train_e2e_model(session_manifest, app_cfg, cfg, tmp_path / "m.pt")
    predictor = PyTorchE2EPredictor(tmp_path / "m.pt", app_cfg)
    samples = [s for s in load_driving_manifest(session_manifest) if s.session_id in ("a", "d")]
    errors = []
    for sample in samples:
        image = cv2.imdecode(np.fromfile(sample.image_path, np.uint8), cv2.IMREAD_COLOR)
        errors.append(predictor.predict(Frame(image, 0.0, 0)).steering - sample.steering)
    assert summary.best_val_steering_mae == pytest.approx(np.mean(np.abs(errors)), abs=1e-5)
    assert summary.best_val_steering_rmse == pytest.approx(np.sqrt(np.mean(np.square(errors))), abs=1e-5)


def test_no_validation_means_no_steering_metrics(tmp_path, manifest, app_cfg):
    summary = train_e2e_model(manifest, app_cfg, replace(FAST, val_ratio=0.0), tmp_path / "m.pt")
    assert summary.best_val_steering_mae is None
    assert summary.best_val_steering_rmse is None
    assert (summary.train_sample_count, summary.val_sample_count) == (8, 0)


def test_worker_seed_differs_per_worker_and_epoch(monkeypatch):
    # PyTorch gives each worker seed = base_seed + worker_id, with a new base_seed every epoch.
    draws = set()
    for seed in (100, 101, 200, 201):
        info = SimpleNamespace(seed=seed, dataset=SimpleNamespace(rng=random.Random(0)))
        monkeypatch.setattr("torch.utils.data.get_worker_info", lambda info=info: info)
        train._seed_worker(seed % 100)
        draws.add(info.dataset.rng.random())
        assert info.dataset.rng.random() != random.Random(0).random()
    assert len(draws) == 4


# init_checkpoint


def test_init_checkpoint_cannot_be_combined_with_pretrained(tmp_path, manifest, checkpoint, app_cfg):
    cfg = replace(FAST, model_name="resnet18", pretrained=True, init_checkpoint=str(checkpoint))
    with pytest.raises(ValueError, match="pretrained"):
        train_e2e_model(manifest, app_cfg, cfg, tmp_path / "m.pt")


def test_init_checkpoint_model_mismatch_is_rejected(tmp_path, manifest, checkpoint, app_cfg):
    cfg = replace(FAST, model_name="resnet18", init_checkpoint=str(checkpoint))
    with pytest.raises(ValueError, match="model_name"):
        train_e2e_model(manifest, app_cfg, cfg, tmp_path / "m.pt")


@pytest.mark.parametrize(
    "changes",
    [{"target_color_order": "BGR"}, {"mean": (0.5, 0.5, 0.5)}, {"std": (0.2, 0.2, 0.2)}],
)
def test_init_checkpoint_normalization_mismatch_is_rejected(
    tmp_path, manifest, checkpoint, app_cfg, changes
):
    runtime = replace(app_cfg, e2e_preprocess=replace(app_cfg.e2e_preprocess, **changes))
    cfg = replace(FAST, init_checkpoint=str(checkpoint))
    with pytest.raises(ValueError, match=next(iter(changes))):
        train_e2e_model(manifest, runtime, cfg, tmp_path / "m.pt")


def test_fine_tuning_with_new_roi_and_resolution(tmp_path, manifest, checkpoint, app_cfg, caplog):
    preprocess = replace(app_cfg.e2e_preprocess, roi_top_ratio=0.45, input_width=96)
    runtime = replace(app_cfg, e2e_preprocess=preprocess)
    # A Path must not leak into the checkpoint, or weights_only loading would fail.
    cfg = replace(FAST, init_checkpoint=checkpoint, stage="finetune", augment=FULL_AUGMENT)
    train_e2e_model(manifest, runtime, cfg, tmp_path / "tuned.pt")
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "roi_top_ratio" in warnings[0] and "input_width" in warnings[0]

    saved = torch.load(tmp_path / "tuned.pt", weights_only=True)
    assert (saved["stage"], saved["init_checkpoint"]) == ("finetune", str(checkpoint))
    assert saved["train_config"]["init_checkpoint"] == str(checkpoint)
    assert saved["train_config"]["augment"] == vars(FULL_AUGMENT)
    verify_preprocess_parity(saved["preprocess_config"], preprocess)
    frame = Frame(random_image(0), 1.0, 0)
    assert not PyTorchE2EPredictor(tmp_path / "tuned.pt", runtime).predict(frame).brake
    with pytest.raises(ValueError, match="roi_top_ratio"):
        PyTorchE2EPredictor(tmp_path / "tuned.pt", app_cfg)


def test_matching_init_checkpoint_does_not_warn(tmp_path, manifest, checkpoint, app_cfg, caplog):
    cfg = replace(FAST, init_checkpoint=str(checkpoint))
    train_e2e_model(manifest, app_cfg, cfg, tmp_path / "m.pt")
    assert not caplog.records


def test_output_must_not_overwrite_init_checkpoint(manifest, checkpoint, app_cfg):
    before = checkpoint.read_bytes()
    with pytest.raises(ValueError, match="init_checkpoint"):
        train_e2e_model(
            manifest, app_cfg, replace(FAST, init_checkpoint=str(checkpoint)), checkpoint
        )
    assert checkpoint.read_bytes() == before


def test_checkpoint_without_init_records_default_stage(checkpoint):
    saved = torch.load(checkpoint, weights_only=True)
    assert (saved["stage"], saved["init_checkpoint"]) == ("train", None)


# presets, CLI and notebook


def test_training_presets():
    pretrain = load_train_config(REPO / "configs" / "pretrain_colab.yaml")
    assert pretrain == TrainConfig(
        model_name="resnet18", pretrained=True, stage="pretrain", epochs=20, batch_size=64,
        learning_rate=3e-4, backbone_lr_scale=0.3, weight_decay=1e-4, use_cosine_lr=True,
        early_stopping_patience=5, horizontal_flip_prob=0.5, steering_loss_weight=1.0,
        throttle_loss_weight=0.0, max_train_straight_ratio=0.45, num_workers=2, device="cuda",
        seed=42, augment=AugmentConfig(0.3, 0.3, 0.3, 0.08, 0.2, 0.03),
    )
    finetune = load_train_config(REPO / "configs" / "finetune_day1.yaml")
    assert finetune == TrainConfig(
        model_name="resnet18", pretrained=False, stage="finetune", epochs=25, batch_size=32,
        learning_rate=3e-4, freeze_backbone_epochs=2, backbone_lr_scale=0.1, weight_decay=1e-4,
        use_cosine_lr=True, early_stopping_patience=6, horizontal_flip_prob=0.5,
        steering_loss_weight=1.0, throttle_loss_weight=0.5, max_train_straight_ratio=0.5,
        num_workers=2, device="cuda", seed=42,
        augment=AugmentConfig(0.2, 0.2, 0.2, 0.03, 0.1, 0.015),
    )


def test_load_train_config_converts_values(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text("learning_rate: 1\nval_sessions: [a, 트랙b]\ninit_checkpoint: x.pt\n", "utf-8")
    assert load_train_config(path) == TrainConfig(
        learning_rate=1.0, val_sessions=("a", "트랙b"), init_checkpoint="x.pt"
    )


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("epoch: 3", "epoch"),
        ("augment: {blur: 0.1}", "blur"),
        ("augment: {blur_prob: 2.0}", "blur_prob"),
        ("augment: 1", "augment"),
        ("learning_rate: 3e-4", "learning_rate"),  # YAML reads this as a string: needs 3.0e-4
        ("epochs: 2.5", "epochs"),
        ("epochs: true", "epochs"),
        ("pretrained: 1", "pretrained"),
        ("val_sessions: a", "val_sessions"),
        ("val_sessions: [1]", "val_sessions"),
        ("init_checkpoint: 1", "init_checkpoint"),
        ("", "mapping"),
        ("epochs: [", "YAML"),
    ],
)
def test_invalid_train_yaml_is_rejected(tmp_path, text, match):
    path = tmp_path / "t.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_train_config(path)


@pytest.fixture
def cli_args(tmp_path, session_manifest) -> list[str]:
    raw = yaml.safe_load((REPO / "configs" / "default.yaml").read_text(encoding="utf-8"))
    raw["e2e_preprocess"].update(input_width=64, input_height=64)
    (tmp_path / "app.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    (tmp_path / "data.json").write_text(json.dumps({"val_sessions": ["트랙c"]}), encoding="utf-8")
    return [
        "--config", str(tmp_path / "app.yaml"), "--manifest", str(session_manifest),
        "--output", str(tmp_path / "out" / "model.pt"), "--epochs", "1",
        "--summary-json", str(tmp_path / "data.json"),
    ]


def test_train_cli_uses_summary_json_and_writes_report(tmp_path, cli_args, capsys):
    train.main(cli_args)
    report = json.loads((tmp_path / "out" / "model_summary.json").read_text(encoding="utf-8"))
    assert report["val_sessions"] == ["트랙c"]
    assert report["epochs_completed"] == 1
    assert report["checkpoint_path"] == str(tmp_path / "out" / "model.pt")
    assert math.isfinite(report["best_val_steering_mae"])
    assert "best_val_steering_mae" in capsys.readouterr().out
    assert torch.load(tmp_path / "out" / "model.pt", weights_only=True)["model_name"]


def test_train_cli_val_session_priority_and_overrides(tmp_path, cli_args, checkpoint):
    preset, report_path = tmp_path / "train.yaml", tmp_path / "report.json"
    preset.write_text("val_sessions: [b]\nepochs: 7\nbatch_size: 4\n", encoding="utf-8")
    args = [*cli_args, "--train-config", str(preset), "--report-json", str(report_path)]
    train.main(args)
    assert json.loads(report_path.read_text(encoding="utf-8"))["val_sessions"] == ["b"]

    train.main([*args, "--val-sessions", "a", "d", "--init-checkpoint", str(checkpoint)])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert (report["val_sessions"], report["epochs_completed"]) == (["a", "d"], 1)
    saved = torch.load(tmp_path / "out" / "model.pt", weights_only=True)
    assert saved["init_checkpoint"] == str(checkpoint)


def test_export_cli(tmp_path, checkpoint, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(export, "export_checkpoint_to_onnx", lambda *a: calls.append(a) or Path(a[1]))
    monkeypatch.setattr(export, "verify_onnx_parity", lambda *a: calls.append(a) or 1.5e-6)
    args = ["--checkpoint", str(checkpoint), "--output", str(tmp_path / "m.onnx")]
    export.main([*args, "--opset", "16"])
    assert len(calls) == 1
    assert calls[0][2] == 16
    assert "max_abs_diff" not in capsys.readouterr().out

    export.main([*args, "--verify", "--atol", "0.01"])
    _, _, sample, atol = calls[-1]
    assert (sample.shape, sample.dtype, atol) == ((1, 3, 64, 64), np.float32, 0.01)
    assert sample.std() > 0.5
    assert "max_abs_diff" in capsys.readouterr().out


def notebook_cells() -> list[str]:
    path = REPO / "notebooks" / "pretrain_e2e_colab.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    for cell in notebook["cells"]:
        assert cell["cell_type"] == "code"
        assert isinstance(cell["outputs"], list)
        assert cell["execution_count"] is None or (type(cell["execution_count"]) is int)
        assert isinstance(cell["metadata"], dict)
    return ["".join(cell["source"]) for cell in notebook["cells"]]


def notebook_command(cell: str, module: str) -> list[str]:
    command = cell.replace("\\\n", " ").split(f"!python -m {module} ")[1].split("\n")[0]
    return shlex.split(command)


def test_notebook_commands_match_the_cli():
    cells = notebook_cells()
    assert len(cells) == 6
    repo_url = "https://github.com/tmdrn1019-cpu/aicoss-autonomous-driving.git"
    assert f'REPO_URL = "{repo_url}"' in cells[0]
    assert "never save an access token" in cells[0]
    assert "pip install -e . onnx onnxruntime" in cells[0]
    assert notebook_command(cells[1], "autocar_delivery.dataset.donkey") == [
        "--catalog", "configs/pretrain_datasets.yaml",
        "--output-dir", "/content/data/pretrain", "--overwrite",
    ]
    assert "verify_sign.jpg" in cells[2] and "dataset_summary.json" in cells[2]

    # Parsing with the real parsers catches renamed or misspelled flags.
    args = train._build_parser().parse_args(notebook_command(cells[3], "autocar_delivery.e2e.train"))
    assert (REPO / args.config).is_file() and (REPO / args.train_config).is_file()
    assert args.manifest == "/content/data/pretrain/manifest.csv"
    assert args.summary_json == "/content/data/pretrain/dataset_summary.json"
    assert (args.output, args.device) == ("/content/weights/pretrained_resnet18.pt", "cuda")
    exported = export._build_parser().parse_args(
        notebook_command(cells[4], "autocar_delivery.e2e.export")
    )
    assert exported.checkpoint == args.output
    assert (exported.output, exported.verify) == ("/content/weights/pretrained_resnet18.onnx", True)
    assert "pretrained_resnet18_summary.json" in cells[4]
    assert "/content/drive/MyDrive/autocar3g_pretrain" in cells[5]
    for name in (
        "pretrained_resnet18.pt", "pretrained_resnet18.onnx", "pretrained_resnet18_summary.json",
        "dataset_summary.json", "verify_sign.jpg",
    ):
        assert name in cells[5]
