"""Vision-to-control models returning (steering, throttle) in logical coordinates."""

from pathlib import Path
from typing import Any

import torch
from torch import nn


class _ControlActivation(nn.Module):
    """Bound raw (B, 2) outputs: tanh steering in [-1, 1], sigmoid throttle in [0, 1]."""

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        return torch.stack((torch.tanh(raw[:, 0]), torch.sigmoid(raw[:, 1])), dim=1)


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class PilotNetLite(nn.Module):
    """Compact CNN; global pooling makes it independent of the input size."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            _conv_block(3, 24),
            _conv_block(24, 36),
            _conv_block(36, 48),
            _conv_block(48, 64),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
            _ControlActivation(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image)


def build_e2e_model(
    model_name: str = "pilotnet_lite", dropout: float = 0.1, pretrained: bool = False
) -> nn.Module:
    """Build a model; dropout applies to pilotnet_lite only.

    pretrained=True starts resnet18 from ImageNet weights, which may download them.
    """
    if model_name == "pilotnet_lite":
        if pretrained:
            raise ValueError("pretrained weights are only supported for 'resnet18'")
        return PilotNetLite(dropout)
    if model_name == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Sequential(nn.Linear(model.fc.in_features, 2), _ControlActivation())
        return model
    raise ValueError(f"unknown model_name {model_name!r}; expected 'pilotnet_lite' or 'resnet18'")


def split_backbone_and_head_params(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split all parameters into (feature backbone, control head)."""
    if isinstance(model, PilotNetLite):
        linears = [module for module in model.layers if isinstance(module, nn.Linear)]
        head = [param for linear in linears for param in linear.parameters()]
    else:
        head = list(model.fc.parameters())
    head_ids = {id(param) for param in head}
    return [param for param in model.parameters() if id(param) not in head_ids], head


def load_e2e_checkpoint(
    checkpoint_path: str | Path, device: str = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Return the trained model in eval mode and the checkpoint it came from."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = build_e2e_model(checkpoint["model_name"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint
