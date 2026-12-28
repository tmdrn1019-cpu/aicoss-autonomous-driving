"""Deterministic training, pre-training and fine-tuning of E2E driving models.

CLI: python -m autocar_delivery.e2e.train --config app.yaml --manifest data.csv --output model.pt
"""

import argparse
import json
import logging
import math
import random
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

import torch
import yaml
from torch import nn
from torch.nn.functional import smooth_l1_loss
from torch.utils.data import DataLoader

from autocar_delivery.config import AppConfig, E2EPreprocessConfig, load_config
from autocar_delivery.dataset.augment import balance_steering_samples
from autocar_delivery.e2e.augment import AugmentConfig
from autocar_delivery.e2e.dataset import DrivingSample, E2EDrivingDataset, load_driving_manifest
from autocar_delivery.e2e.inference import _matches
from autocar_delivery.e2e.model import build_e2e_model, split_backbone_and_head_params

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True)
class TrainConfig:
    model_name: str = "pilotnet_lite"
    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 1e-3
    val_ratio: float = 0.2  # share of sessions if the manifest has several, else of frames
    horizontal_flip_prob: float = 0.5
    steering_loss_weight: float = 1.0
    throttle_loss_weight: float = 0.5
    seed: int = 42
    device: str = "cpu"
    pretrained: bool = False  # ImageNet weights; may download them
    init_checkpoint: str | None = None
    freeze_backbone_epochs: int = 0
    backbone_lr_scale: float = 1.0
    weight_decay: float = 0.0
    use_cosine_lr: bool = False
    early_stopping_patience: int = 0  # 0 disables early stopping
    num_workers: int = 0
    val_sessions: tuple[str, ...] = ()  # exact held-out session_ids; overrides val_ratio
    max_train_straight_ratio: float = 1.0  # 1.0 disables balancing
    straight_eps: float = 0.05
    augment: AugmentConfig = AugmentConfig()
    stage: str = "train"


@dataclass(frozen=True)
class TrainSummary:
    checkpoint_path: Path
    epochs_completed: int
    final_train_loss: float
    final_val_loss: float | None
    best_val_loss: float | None
    best_val_steering_mae: float | None = None
    best_val_steering_rmse: float | None = None
    train_sample_count: int = 0
    val_sample_count: int = 0
    val_sessions: tuple[str, ...] = ()


def _parse_yaml_value(default: Any, value: Any, where: str) -> Any:
    if is_dataclass(default):
        return _parse_yaml_mapping(default, value, where)
    if isinstance(default, tuple):
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"{where} must be a list of strings, got {value!r}")
        return tuple(value)
    if default is None:  # init_checkpoint
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{where} must be a string or null, got {value!r}")
        return value
    if isinstance(default, float) and type(value) is int:
        return float(value)
    if type(value) is not type(default):
        raise ValueError(f"{where} must be {type(default).__name__}, got {value!r}")
    return value


def _parse_yaml_mapping(defaults: T, raw: Any, where: str) -> T:
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping, got {raw!r}")
    unknown = raw.keys() - {field.name for field in fields(defaults)}
    if unknown:
        raise ValueError(f"{where}: unknown {sorted(map(str, unknown))}")
    return replace(
        defaults,
        **{
            key: _parse_yaml_value(getattr(defaults, key), value, f"{where}.{key}")
            for key, value in raw.items()
        },
    )


def load_train_config(yaml_path: str | Path) -> TrainConfig:
    """Load a training preset; omitted keys keep the TrainConfig defaults."""
    try:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {yaml_path}: {exc}") from exc
    return _parse_yaml_mapping(TrainConfig(), raw, "train config")


def _validate(cfg: TrainConfig) -> None:
    for name, valid, rule in (
        ("epochs", cfg.epochs >= 1, ">= 1"),
        ("batch_size", cfg.batch_size >= 1, ">= 1"),
        ("val_ratio", 0.0 <= cfg.val_ratio < 1.0, "in [0, 1)"),
        ("freeze_backbone_epochs", cfg.freeze_backbone_epochs >= 0, ">= 0"),
        ("backbone_lr_scale", cfg.backbone_lr_scale > 0.0, "> 0"),
        ("weight_decay", cfg.weight_decay >= 0.0, ">= 0"),
        ("early_stopping_patience", cfg.early_stopping_patience >= 0, ">= 0"),
        ("num_workers", cfg.num_workers >= 0, ">= 0"),
        ("max_train_straight_ratio", 0.0 < cfg.max_train_straight_ratio <= 1.0, "in (0, 1]"),
    ):
        if not valid:
            raise ValueError(f"{name} must be {rule}, got {getattr(cfg, name)}")
    if cfg.pretrained and cfg.init_checkpoint:
        raise ValueError("pretrained=True and init_checkpoint cannot be combined")


def _split_samples(
    samples: list[DrivingSample], cfg: TrainConfig, rng: random.Random
) -> tuple[list[DrivingSample], list[DrivingSample], tuple[str, ...]]:
    """Return (train samples, validation samples, held-out sessions)."""

    def held_out_count(total: int) -> int:
        return min(max(1, round(total * cfg.val_ratio)), total - 1)

    sessions = sorted({sample.session_id for sample in samples if sample.session_id})
    if cfg.val_sessions:
        held_out = set(cfg.val_sessions)
        unknown = held_out.difference(sessions)
        if unknown:
            raise ValueError(f"val_sessions not in the manifest: {sorted(unknown)}")
    elif cfg.val_ratio > 0 and len(sessions) >= 2:
        rng.shuffle(sessions)
        held_out = set(sessions[: held_out_count(len(sessions))])
    else:
        # Without several sessions, near-identical neighbor frames can land on both sides, so
        # the validation loss looks better than it is.
        rng.shuffle(samples)
        count = held_out_count(len(samples)) if cfg.val_ratio > 0 and len(samples) >= 2 else 0
        return samples[count:], samples[:count], ()
    train_samples = [sample for sample in samples if sample.session_id not in held_out]
    val_samples = [sample for sample in samples if sample.session_id in held_out]
    if not train_samples:
        raise ValueError("val_sessions leaves no training samples")
    return train_samples, val_samples, tuple(sorted(held_out))


def _load_init_checkpoint(
    model: nn.Module, cfg: TrainConfig, preprocess_cfg: E2EPreprocessConfig
) -> None:
    checkpoint = torch.load(cfg.init_checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["model_name"] != cfg.model_name:
        raise ValueError(
            f"init_checkpoint model_name is {checkpoint['model_name']!r}, not {cfg.model_name!r}"
        )
    saved = checkpoint["preprocess_config"]
    diffs = {
        field.name: f"{field.name}: checkpoint={saved.get(field.name)!r}, "
        f"runtime={getattr(preprocess_cfg, field.name)!r}"
        for field in fields(preprocess_cfg)
        if not _matches(saved.get(field.name), getattr(preprocess_cfg, field.name))
    }
    # The weights depend on these; ROI and resolution may be retuned for the real camera.
    strict = [diffs.pop(key) for key in ("target_color_order", "mean", "std") if key in diffs]
    if strict:
        raise ValueError("init_checkpoint preprocess mismatch: " + "; ".join(strict))
    if diffs:
        logger.warning("fine-tuning with changed preprocessing: %s", "; ".join(diffs.values()))
    model.load_state_dict(checkpoint["state_dict"])


def _build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    if cfg.weight_decay == 0.0 and cfg.backbone_lr_scale == 1.0:
        return torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    backbone, head = split_backbone_and_head_params(model)
    groups = [
        {"params": backbone, "lr": cfg.learning_rate * cfg.backbone_lr_scale},
        {"params": head, "lr": cfg.learning_rate},
    ]
    if cfg.weight_decay > 0.0:
        return torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    return torch.optim.Adam(groups)


def _seed_worker(worker_id: int) -> None:
    # info.seed is base_seed + worker_id. PyTorch draws a new base_seed from the loader's seeded
    # generator each epoch, so runs repeat but epochs and workers do not.
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = random.Random(info.seed)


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


def _predict(
    model: nn.Module, loader: DataLoader, cfg: TrainConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return all (predictions, targets) of a loader on the CPU."""
    model.eval()
    preds, all_targets = [], []
    with torch.inference_mode():
        for images, targets in loader:
            preds.append(model(images.to(cfg.device)).cpu())
            all_targets.append(targets)
    return torch.cat(preds), torch.cat(all_targets)


def _evaluate(pred: torch.Tensor, target: torch.Tensor, cfg: TrainConfig) -> float:
    return _control_loss(pred, target, cfg).item()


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
    _validate(train_cfg)
    output_checkpoint = Path(output_checkpoint)
    init_checkpoint = str(train_cfg.init_checkpoint) if train_cfg.init_checkpoint else None
    if init_checkpoint and Path(init_checkpoint).resolve() == output_checkpoint.resolve():
        raise ValueError("output_checkpoint would overwrite init_checkpoint")
    samples = load_driving_manifest(manifest_csv, data_root)
    if not samples:
        raise ValueError(f"no samples in {manifest_csv}")

    torch.manual_seed(train_cfg.seed)
    rng = random.Random(train_cfg.seed)
    train_samples, val_samples, val_sessions = _split_samples(samples, train_cfg, rng)
    if train_cfg.max_train_straight_ratio < 1.0:
        # Only reads .steering, so it takes DrivingSample as well as ManifestRow.
        train_samples = balance_steering_samples(
            train_samples,
            train_cfg.straight_eps,
            train_cfg.max_train_straight_ratio,
            seed=rng.getrandbits(32),
        )

    loader_options = {
        "batch_size": train_cfg.batch_size,
        "num_workers": train_cfg.num_workers,
        "worker_init_fn": _seed_worker,
        "pin_memory": train_cfg.device.startswith("cuda"),
    }
    train_loader = DataLoader(
        E2EDrivingDataset(
            train_samples,
            app_cfg.e2e_preprocess,
            horizontal_flip_prob=train_cfg.horizontal_flip_prob,
            rng=rng,
            augment_cfg=train_cfg.augment,
        ),
        shuffle=True,
        generator=torch.Generator().manual_seed(train_cfg.seed),
        **loader_options,
    )
    val_loader = DataLoader(
        E2EDrivingDataset(val_samples, app_cfg.e2e_preprocess), **loader_options
    )

    model = build_e2e_model(train_cfg.model_name, pretrained=train_cfg.pretrained)
    if init_checkpoint:
        _load_init_checkpoint(model, train_cfg, app_cfg.e2e_preprocess)
    elif train_cfg.freeze_backbone_epochs > 0 and not train_cfg.pretrained:
        logger.warning("freezing a randomly initialized backbone; is init_checkpoint missing?")
    model.to(train_cfg.device)
    optimizer = _build_optimizer(model, train_cfg)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg.epochs)
        if train_cfg.use_cosine_lr
        else None
    )
    backbone, _ = split_backbone_and_head_params(model)

    val_loss = best_val_loss = best_state = best_mae = best_rmse = None
    epochs_without_improvement = 0
    for epoch in range(1, train_cfg.epochs + 1):
        for param in backbone:
            param.requires_grad = epoch > train_cfg.freeze_backbone_epochs
        train_loss = _train_epoch(model, train_loader, optimizer, train_cfg)
        if scheduler:
            scheduler.step()
        message = f"epoch {epoch}/{train_cfg.epochs} train_loss={train_loss:.5f}"
        if val_samples:
            pred, target = _predict(model, val_loader, train_cfg)
            val_loss = _evaluate(pred, target, train_cfg)
            error = pred[:, 0] - target[:, 0]
            mae, rmse = error.abs().mean().item(), error.square().mean().sqrt().item()
            message += f" val_loss={val_loss:.5f} steering_mae={mae:.4f} steering_rmse={rmse:.4f}"
        logger.info(message)
        if not math.isfinite(train_loss) or (val_loss is not None and not math.isfinite(val_loss)):
            raise RuntimeError(f"non-finite loss at epoch {epoch}: {train_loss=}, {val_loss=}")
        if val_loss is None:
            continue
        if best_val_loss is None or val_loss < best_val_loss:
            best_val_loss, best_state = val_loss, _cpu_state(model)
            best_mae, best_rmse = mae, rmse
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement == train_cfg.early_stopping_patience:
                logger.info("early stopping: no improvement for %d epochs", epochs_without_improvement)
                break

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # Built-in types and tensors only, so torch.load(weights_only=True) works.
    torch.save(
        {
            "model_name": train_cfg.model_name,
            "state_dict": best_state or _cpu_state(model),
            "preprocess_config": asdict(app_cfg.e2e_preprocess),
            "camera_color_order": app_cfg.camera.color_order,
            "train_config": {
                **asdict(train_cfg),
                "val_sessions": list(train_cfg.val_sessions),
                "init_checkpoint": init_checkpoint,
            },
            "stage": train_cfg.stage,
            "init_checkpoint": init_checkpoint,
        },
        output_checkpoint,
    )
    return TrainSummary(
        checkpoint_path=output_checkpoint,
        epochs_completed=epoch,
        final_train_loss=train_loss,
        final_val_loss=val_loss,
        best_val_loss=best_val_loss,
        best_val_steering_mae=best_mae,
        best_val_steering_rmse=best_rmse,
        train_sample_count=len(train_samples),
        val_sample_count=len(val_samples),
        val_sessions=val_sessions,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or fine-tune an E2E driving model.")
    parser.add_argument("--config", required=True, help="app YAML, e.g. configs/default.yaml")
    parser.add_argument("--manifest", required=True, help="driving manifest CSV")
    parser.add_argument("--output", required=True, help="checkpoint to write (.pt)")
    parser.add_argument("--train-config", help="training preset YAML")
    parser.add_argument(
        "--summary-json",
        help="dataset summary; its val_sessions apply unless set by --val-sessions or the preset",
    )
    parser.add_argument("--init-checkpoint", help="checkpoint to fine-tune from")
    parser.add_argument("--val-sessions", nargs="+", help="session_ids held out for validation")
    parser.add_argument("--device", help="cpu or cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--report-json", help="default: <output stem>_summary.json next to output")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    train_cfg = load_train_config(args.train_config) if args.train_config else TrainConfig()
    val_sessions = args.val_sessions or train_cfg.val_sessions
    if not val_sessions and args.summary_json:
        val_sessions = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))[
            "val_sessions"
        ]
    train_cfg = replace(
        train_cfg,
        val_sessions=tuple(val_sessions),
        init_checkpoint=args.init_checkpoint or train_cfg.init_checkpoint,
        device=args.device or train_cfg.device,
        epochs=train_cfg.epochs if args.epochs is None else args.epochs,
    )
    summary = train_e2e_model(args.manifest, load_config(args.config), train_cfg, args.output)

    output = Path(args.output)
    report_path = Path(args.report_json or output.with_name(f"{output.stem}_summary.json"))
    report = {**asdict(summary), "checkpoint_path": str(summary.checkpoint_path)}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
