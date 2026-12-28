"""End-to-end driving model training and inference."""

from autocar_delivery.e2e.dataset import DrivingSample, E2EDrivingDataset, load_driving_manifest
from autocar_delivery.e2e.export import export_checkpoint_to_onnx, verify_onnx_parity
from autocar_delivery.e2e.inference import (
    OnnxE2EPredictor,
    PyTorchE2EPredictor,
    verify_preprocess_parity,
)
from autocar_delivery.e2e.model import PilotNetLite, build_e2e_model
from autocar_delivery.e2e.train import TrainConfig, TrainSummary, train_e2e_model

__all__ = [
    "DrivingSample",
    "E2EDrivingDataset",
    "OnnxE2EPredictor",
    "PilotNetLite",
    "PyTorchE2EPredictor",
    "TrainConfig",
    "TrainSummary",
    "build_e2e_model",
    "export_checkpoint_to_onnx",
    "load_driving_manifest",
    "train_e2e_model",
    "verify_onnx_parity",
    "verify_preprocess_parity",
]
