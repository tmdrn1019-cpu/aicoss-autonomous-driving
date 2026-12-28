"""Deterministic training of E2E driving models."""

import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss
from torch.utils.data import DataLoader

from autocar_delivery.config import AppConfig
from autocar_delivery.e2e.dataset import E2EDrivingDataset, load_driving_manifest
from autocar_delivery.e2e.model import build_e2e_model


@dataclass(frozen=True)
class TrainConfig:
    model_name: str = "pilotnet_lite"
    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 1e-3
    val_ratio: float = 0.2
    horizontal_flip_prob: float = 0.5
    steering_loss_weight: float = 1.0
    throttle_loss_weight: float = 0.5
    seed: int = 42
    device: str = "cpu"


@dataclass(frozen=True)
class TrainSummary:
    checkpoint_path: Path
    epochs_completed: int
    final_train_loss: float
    final_val_loss: float | None
    best_val_loss: float | None


def _control_loss(pred: torch.Tensor, target: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    return cfg.steering_loss_weight * smooth_l1_loss(
        pred[:, 0], target[:, 0]
    ) + cfg.throttle_loss_weight * smooth_l1_loss(pred[:, 1], target[:, 1])


def _train_epoch(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, cfg: TrainConfig
) -> float:
    model.train()
    total, count = 0.0, 0
    for images, targets in loader:
        images, targets = images.to(cfg.device), targets.to(cfg.device)
        loss = _control_loss(model(images), targets, cfg)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(images)
        count += len(images)
    return total / count


def _evaluate(model: nn.Module, loader: DataLoader, cfg: TrainConfig) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.inference_mode():
        for images, targets in loader:
            images, targets = images.to(cfg.device), targets.to(cfg.device)
            total += _control_loss(model(images), targets, cfg).item() * len(images)
            count += len(images)
    return total / count


def _cpu_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_e2e_model(
    manifest_csv: str | Path,
    app_cfg: AppConfig,
    train_cfg: TrainConfig,
    output_checkpoint: str | Path,
    data_root: str | Path | None = None,
) -> TrainSummary:
    """Train on a manifest and save the best (or, without validation, the last) weights."""
    if train_cfg.epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {train_cfg.epochs}")
    if train_cfg.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {train_cfg.batch_size}")
    if not 0.0 <= train_cfg.val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0, 1), got {train_cfg.val_ratio}")
    samples = load_driving_manifest(manifest_csv, data_root)
    if not samples:
        raise ValueError(f"no samples in {manifest_csv}")

    torch.manual_seed(train_cfg.seed)
    rng = random.Random(train_cfg.seed)
    # shortcut: random per-frame split, so near-identical neighbor frames can land on both sides;
    # split by recording session once the dataset manifest carries one.
    rng.shuffle(samples)
    val_count = 0
    if train_cfg.val_ratio > 0 and len(samples) >= 2:
        val_count = min(max(1, round(len(samples) * train_cfg.val_ratio)), len(samples) - 1)
    val_samples, train_samples = samples[:val_count], samples[val_count:]

    train_loader = DataLoader(
        E2EDrivingDataset(
            train_samples,
            app_cfg.e2e_preprocess,
            horizontal_flip_prob=train_cfg.horizontal_flip_prob,
            rng=rng,
        ),
        batch_size=train_cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(train_cfg.seed),
    )
    val_loader = DataLoader(
        E2EDrivingDataset(val_samples, app_cfg.e2e_preprocess), batch_size=train_cfg.batch_size
    )

    model = build_e2e_model(train_cfg.model_name).to(train_cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate)
    val_loss = best_val_loss = best_state = None
    for epoch in range(1, train_cfg.epochs + 1):
        train_loss = _train_epoch(model, train_loader, optimizer, train_cfg)
        if val_samples:
            val_loss = _evaluate(model, val_loader, train_cfg)
        if not math.isfinite(train_loss) or (val_loss is not None and not math.isfinite(val_loss)):
            raise RuntimeError(f"non-finite loss at epoch {epoch}: {train_loss=}, {val_loss=}")
        if val_loss is not None and (best_val_loss is None or val_loss < best_val_loss):
            best_val_loss, best_state = val_loss, _cpu_state(model)

    output_checkpoint = Path(output_checkpoint)
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # Built-in types and tensors only, so torch.load(weights_only=True) works.
    torch.save(
        {
            "model_name": train_cfg.model_name,
            "state_dict": best_state or _cpu_state(model),
            "preprocess_config": asdict(app_cfg.e2e_preprocess),
            "camera_color_order": app_cfg.camera.color_order,
            "train_config": asdict(train_cfg),
        },
        output_checkpoint,
    )
    return TrainSummary(
        checkpoint_path=output_checkpoint,
        epochs_completed=train_cfg.epochs,
        final_train_loss=train_loss,
        final_val_loss=val_loss,
        best_val_loss=best_val_loss,
    )
