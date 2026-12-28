"""ONNX export of trained checkpoints and its numerical parity check."""

import inspect
from pathlib import Path

import numpy as np
import torch

from autocar_delivery.e2e.model import load_e2e_checkpoint


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path, output_onnx_path: str | Path, opset_version: int = 17
) -> Path:
    """Export a checkpoint with a dynamic batch axis; needs the onnx package."""
    try:
        import onnx  # noqa: F401  (torch.onnx.export needs it)
    except ImportError as exc:
        raise RuntimeError(
            "onnx package is required for ONNX export; install it with `pip install onnx`."
        ) from exc

    model, checkpoint = load_e2e_checkpoint(checkpoint_path)
    preprocess = checkpoint["preprocess_config"]
    dummy_input = torch.zeros(1, 3, preprocess["input_height"], preprocess["input_width"])
    output_onnx_path = Path(output_onnx_path)
    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    # Older PyTorch has no dynamo argument and always uses the TorchScript exporter.
    has_dynamo = "dynamo" in inspect.signature(torch.onnx.export).parameters
    torch.onnx.export(
        model,
        (dummy_input,),
        str(output_onnx_path),
        input_names=["image"],
        output_names=["control"],
        dynamic_axes={"image": {0: "batch"}, "control": {0: "batch"}},
        opset_version=opset_version,
        **({"dynamo": False} if has_dynamo else {}),
    )
    return output_onnx_path


def verify_onnx_parity(
    checkpoint_path: str | Path,
    onnx_path: str | Path,
    sample_input: np.ndarray,
    atol: float = 1e-4,
) -> float:
    """Return the largest PyTorch/ONNX output difference; raises ValueError above atol."""
    import onnxruntime

    model, _ = load_e2e_checkpoint(checkpoint_path)
    with torch.inference_mode():
        expected = model(torch.from_numpy(sample_input)).numpy()
    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    actual = session.run(["control"], {"image": sample_input})[0]
    max_abs_diff = float(np.abs(expected - actual).max())
    if not max_abs_diff <= atol:  # also rejects NaN
        raise ValueError(f"ONNX parity failed: max abs diff {max_abs_diff} > {atol}")
    return max_abs_diff
