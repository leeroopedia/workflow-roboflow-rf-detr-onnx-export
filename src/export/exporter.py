"""
Export RF-DETR models to ONNX format.

Wraps the rfdetr export API, handling model preparation, dummy input
generation, and torch.onnx.export with configurable parameters.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


def export_to_onnx(
    model,
    output_dir: str = "output",
    opset_version: int = 17,
    verbose: bool = True,
    batch_size: int = 1,
    input_shape: Optional[Tuple[int, int]] = None,
    backbone_only: bool = False,
    simplify: bool = False,
    force: bool = False,
) -> Path:
    """Export an RF-DETR model to ONNX format.

    This calls the rfdetr built-in export method which:
    1. Switches the model to eval/export mode
    2. Creates a dummy input tensor of the correct shape
    3. Runs torch.onnx.export with constant folding
    4. Optionally simplifies the graph with onnxsim

    Args:
        model: An initialized RFDETR model instance.
        output_dir: Directory where the ONNX file will be saved.
        opset_version: ONNX opset version (default: 17).
        verbose: Print verbose export logs.
        batch_size: Batch size for the exported model.
        input_shape: Custom (height, width) tuple. Must be divisible by 14.
            If None, uses the model's default resolution.
        backbone_only: If True, export only the backbone feature extractor.
        simplify: If True, run ONNX graph simplification after export.
        force: If True, overwrite existing simplified file.

    Returns:
        Path to the exported ONNX file.

    Raises:
        ImportError: If ONNX export dependencies are not installed.
        ValueError: If input_shape dimensions are not divisible by 14.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if input_shape is not None:
        h, w = input_shape
        if h % 14 != 0 or w % 14 != 0:
            raise ValueError(
                f"Input shape ({h}, {w}) must be divisible by 14 "
                f"(patch size constraint). Try ({(h // 14) * 14}, {(w // 14) * 14})."
            )

    export_kwargs = {
        "output_dir": output_dir,
        "opset_version": opset_version,
        "verbose": verbose,
        "batch_size": batch_size,
        "backbone_only": backbone_only,
        "simplify": simplify,
        "force": force,
    }

    if input_shape is not None:
        export_kwargs["shape"] = input_shape

    logger.info("Starting ONNX export to %s", output_dir)
    logger.info(
        "Parameters: opset=%d, batch_size=%d, backbone_only=%s, simplify=%s",
        opset_version, batch_size, backbone_only, simplify,
    )

    model.export(**export_kwargs)

    # Determine the output file name
    prefix = "backbone_model" if backbone_only else "inference_model"
    if simplify:
        onnx_file = output_path / f"{prefix}.sim.onnx"
        if not onnx_file.exists():
            onnx_file = output_path / f"{prefix}.onnx"
    else:
        onnx_file = output_path / f"{prefix}.onnx"

    logger.info("ONNX export complete: %s", onnx_file)
    return onnx_file
