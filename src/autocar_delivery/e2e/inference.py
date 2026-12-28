"""Predictors that apply training-time preprocessing and clamp outputs to control limits.

Commands are in logical coordinates; steering_sign is applied later, at the actuator boundary.
"""

import math
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch

from autocar_delivery.config import AppConfig, E2EPreprocessConfig
from autocar_delivery.e2e.model import load_e2e_checkpoint
from autocar_delivery.preprocessing import preprocess_e2e_frame
from autocar_delivery.safety import sanitize_and_clamp_command
from autocar_delivery.types import ControlCommand, Frame


def _matches(saved: Any, runtime: Any) -> bool:
    if isinstance(runtime, (list, tuple)):
        return (
            isinstance(saved, (list, tuple))
            and len(saved) == len(runtime)
            and all(map(_matches, saved, runtime))
        )
    if isinstance(runtime, (int, float)) and isinstance(saved, (int, float)):
        return math.isclose(saved, runtime, abs_tol=1e-9)
    return saved == runtime


def verify_preprocess_parity(
    saved_preprocess: dict[str, Any], runtime_cfg: E2EPreprocessConfig
) -> None:
    """Raise ValueError if runtime preprocessing differs from what the model was trained with."""
    diffs = []
    for field in fields(E2EPreprocessConfig):
        saved = saved_preprocess.get(field.name, "<missing>")
        runtime = getattr(runtime_cfg, field.name)
        if not _matches(saved, runtime):
            diffs.append(f"{field.name}: checkpoint={saved!r}, runtime={runtime!r}")
    if diffs:
        raise ValueError("preprocess config mismatch: " + "; ".join(diffs))


def _to_command(
    steering: float, throttle: float, frame: Frame, source: str, cfg: AppConfig
) -> ControlCommand:
    cmd = ControlCommand(
        float(steering), float(throttle), timestamp_s=frame.timestamp_s, source=source
    )
    return sanitize_and_clamp_command(cmd, cfg.control_limits)


class PyTorchE2EPredictor:
    def __init__(
        self,
        checkpoint_path: str | Path,
        app_cfg: AppConfig,
        device: str = "cpu",
        allow_pretrain: bool = False,
    ) -> None:
        self._cfg = app_cfg
        self._device = device
        self._model, checkpoint = load_e2e_checkpoint(checkpoint_path, device)
        if checkpoint.get("stage") == "pretrain" and not allow_pretrain:
            raise ValueError(
                "refusing to load a 'pretrain' stage checkpoint for driving inference "
                "(throttle head is untrained); fine-tune first or pass allow_pretrain=True "
                "for offline diagnostics"
            )
        verify_preprocess_parity(checkpoint["preprocess_config"], app_cfg.e2e_preprocess)

    def predict(self, frame: Frame) -> ControlCommand:
        chw = preprocess_e2e_frame(
            frame.image,
            self._cfg.e2e_preprocess,
            input_color_order=self._cfg.camera.color_order,
        )
        with torch.inference_mode():
            output = self._model(torch.from_numpy(chw).unsqueeze(0).to(self._device))
        steering, throttle = output[0].tolist()
        return _to_command(steering, throttle, frame, "e2e_pytorch", self._cfg)


class OnnxE2EPredictor:
    """Runs an exported model.

    The ONNX file carries no preprocess config, so only its input size is checked (by
    ONNXRuntime); ROI, color order, mean and std must be kept equal to training by the caller.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        app_cfg: AppConfig,
        providers: Sequence[str] | None = None,
    ) -> None:
        import onnxruntime

        self._cfg = app_cfg
        self._session = onnxruntime.InferenceSession(
            str(onnx_path), providers=list(providers) if providers else ["CPUExecutionProvider"]
        )

    def predict(self, frame: Frame) -> ControlCommand:
        chw = preprocess_e2e_frame(
            frame.image,
            self._cfg.e2e_preprocess,
            input_color_order=self._cfg.camera.color_order,
        )
        steering, throttle = self._session.run(["control"], {"image": chw[None]})[0][0]
        return _to_command(steering, throttle, frame, "e2e_onnx", self._cfg)
