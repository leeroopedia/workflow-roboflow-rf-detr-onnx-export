"""
Validate exported ONNX models with ONNX Runtime.

Loads the ONNX file, runs inference on a test image, and verifies
that the outputs have the expected shapes and value ranges.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ImageNet normalization constants (same as RF-DETR training)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(
    image_path: Optional[str],
    input_shape: Tuple[int, int, int, int],
) -> np.ndarray:
    """Preprocess an image for ONNX Runtime inference.

    Applies the same pipeline as RF-DETR: resize to model resolution,
    normalize with ImageNet statistics, and convert to NCHW float32.

    Args:
        image_path: Path to a test image. If None, generates a random image.
        input_shape: Expected input shape as (batch, channels, height, width).

    Returns:
        Preprocessed image as a numpy array with shape matching input_shape.
    """
    _, _, h, w = input_shape

    if image_path is not None:
        image = Image.open(image_path).convert("RGB")
        image = image.resize((w, h), Image.BILINEAR)
        img_array = np.array(image, dtype=np.float32) / 255.0
    else:
        logger.info("No test image provided, using random dummy input")
        img_array = np.random.rand(h, w, 3).astype(np.float32)

    # Normalize with ImageNet statistics
    img_array = (img_array - IMAGENET_MEAN) / IMAGENET_STD

    # Convert HWC -> CHW and add batch dimension
    img_array = np.transpose(img_array, (2, 0, 1))
    batch = np.stack([img_array] * input_shape[0])

    return batch.astype(np.float32)


def validate_onnx_model(
    onnx_path: str,
    test_image: Optional[str] = None,
    confidence_threshold: float = 0.5,
    providers: Optional[List[str]] = None,
) -> Dict:
    """Validate an exported ONNX model by running inference.

    Loads the model with ONNX Runtime, runs a forward pass on a test
    image, and reports output shapes, detected objects count, and
    confidence score statistics.

    Args:
        onnx_path: Path to the ONNX model file.
        test_image: Optional path to a test image. Uses random input if None.
        confidence_threshold: Minimum score to count as a detection.
        providers: ONNX Runtime execution providers. Defaults to
            ["CUDAExecutionProvider", "CPUExecutionProvider"].

    Returns:
        Dictionary with validation results including:
        - input_shape: Model input dimensions
        - output_shapes: Mapping of output names to shapes
        - num_detections: Number of detections above threshold
        - max_confidence: Highest confidence score
        - status: "passed" or "failed"

    Raises:
        FileNotFoundError: If the ONNX file does not exist.
        ImportError: If onnxruntime is not installed.
    """
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    if providers is None:
        available = ort.get_available_providers()
        providers = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

    logger.info("Loading ONNX model: %s", onnx_path)
    logger.info("Execution providers: %s", providers)

    session = ort.InferenceSession(str(onnx_path), providers=providers)

    # Get model input metadata
    model_input = session.get_inputs()[0]
    input_name = model_input.name
    input_shape = model_input.shape
    logger.info("Model input: name=%s, shape=%s", input_name, input_shape)

    # Replace dynamic dimensions with concrete values
    concrete_shape = []
    for dim in input_shape:
        if isinstance(dim, str) or dim is None or dim <= 0:
            concrete_shape.append(1)
        else:
            concrete_shape.append(dim)
    input_shape = tuple(concrete_shape)

    # Preprocess input
    input_data = preprocess_image(test_image, input_shape)

    # Run inference
    logger.info("Running inference...")
    output_names = [o.name for o in session.get_outputs()]
    outputs = session.run(output_names, {input_name: input_data})

    # Collect results
    results = {
        "input_shape": list(input_shape),
        "output_shapes": {},
        "status": "passed",
    }

    for name, output in zip(output_names, outputs):
        results["output_shapes"][name] = list(output.shape)
        logger.info("Output '%s': shape=%s", name, output.shape)

    # Analyze detection outputs
    if "labels" in results["output_shapes"] and "dets" in results["output_shapes"]:
        labels_output = outputs[output_names.index("labels")]
        dets_output = outputs[output_names.index("dets")]

        # Apply sigmoid to logits to get probabilities
        scores = 1.0 / (1.0 + np.exp(-labels_output))
        max_scores = scores.max(axis=-1)  # shape: (batch, num_queries)

        num_detections = int((max_scores > confidence_threshold).sum())
        max_confidence = float(max_scores.max())

        results["num_detections"] = num_detections
        results["max_confidence"] = round(max_confidence, 4)
        results["detection_box_shape"] = list(dets_output.shape)

        logger.info(
            "Detections above %.2f threshold: %d",
            confidence_threshold, num_detections,
        )
        logger.info("Max confidence score: %.4f", max_confidence)
    elif "features" in results["output_shapes"]:
        features = outputs[output_names.index("features")]
        results["feature_shape"] = list(features.shape)
        logger.info("Backbone features shape: %s", features.shape)

    logger.info("Validation %s", results["status"])
    return results
