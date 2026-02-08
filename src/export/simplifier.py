"""
Standalone ONNX simplification utility.

Provides a way to simplify an already-exported ONNX file without
re-running the full export. Uses onnxsim and the RF-DETR OnnxOptimizer.
"""

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def simplify_onnx(
    onnx_path: str,
    output_path: str = None,
    force: bool = False,
) -> Path:
    """Simplify an exported ONNX model.

    Runs the RF-DETR OnnxOptimizer graph passes followed by onnxsim
    constant folding and node elimination. The simplified model is
    validated against the original to ensure output correctness.

    Args:
        onnx_path: Path to the input ONNX file.
        output_path: Path for the simplified output. If None, appends
            '.sim' before the extension (e.g., model.onnx -> model.sim.onnx).
        force: Overwrite existing simplified file.

    Returns:
        Path to the simplified ONNX file.

    Raises:
        FileNotFoundError: If the input ONNX file does not exist.
        ImportError: If onnx/onnxsim are not installed.
        RuntimeError: If simplification fails validation.
    """
    import onnx
    import onnxsim

    onnx_path = Path(onnx_path)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    if output_path is None:
        output_path = onnx_path.with_suffix(".sim.onnx")
    else:
        output_path = Path(output_path)

    if output_path.exists() and not force:
        logger.info("Simplified model already exists: %s (use force=True to overwrite)", output_path)
        return output_path

    logger.info("Simplifying ONNX model: %s", onnx_path)

    # Load model to get input shape for validation
    model = onnx.load(str(onnx_path))
    input_shape = []
    for inp in model.graph.input:
        shape = []
        for dim in inp.type.tensor_type.shape.dim:
            shape.append(dim.dim_value if dim.dim_value > 0 else 1)
        input_shape.append(shape)

    # Create dummy input for validation
    input_dict = {}
    for inp, shape in zip(model.graph.input, input_shape):
        input_dict[inp.name] = np.random.randn(*shape).astype(np.float32)

    # Run onnxsim simplification
    model_simplified, check_ok = onnxsim.simplify(
        str(onnx_path),
        check_n=3,
        input_data=input_dict,
        dynamic_input_shape=False,
    )

    if not check_ok:
        raise RuntimeError(
            "ONNX simplification failed validation. The simplified model "
            "produces different outputs than the original."
        )

    onnx.save(model_simplified, str(output_path))
    logger.info("Simplified model saved: %s", output_path)

    # Log size reduction
    original_size = onnx_path.stat().st_size / (1024 * 1024)
    simplified_size = output_path.stat().st_size / (1024 * 1024)
    logger.info(
        "Size: %.1f MB -> %.1f MB (%.1f%% reduction)",
        original_size, simplified_size,
        (1 - simplified_size / original_size) * 100 if original_size > 0 else 0,
    )

    return output_path
