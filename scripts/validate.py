#!/usr/bin/env python3
"""
Validate an exported RF-DETR ONNX model.

Loads the ONNX file with ONNX Runtime, runs inference on a test image,
and reports output shapes, detection counts, and confidence statistics.

Usage:
    python scripts/validate.py output/inference_model.onnx
    python scripts/validate.py output/inference_model.sim.onnx --test-image photo.jpg
    python scripts/validate.py model.onnx --confidence-threshold 0.3
    python scripts/validate.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.validation.validator import validate_onnx_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "onnx_path",
        help="Path to the ONNX model file",
    )
    parser.add_argument(
        "--test-image", type=str, default=None,
        help="Path to a test image (uses random input if not provided)",
    )
    parser.add_argument(
        "--confidence-threshold", type=float, default=0.5,
        help="Minimum score to count as a detection (default: 0.5)",
    )
    parser.add_argument(
        "--output-json", type=str, default=None,
        help="Save validation results to a JSON file",
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("RF-DETR ONNX Model Validation")
    logger.info("=" * 60)

    results = validate_onnx_model(
        onnx_path=args.onnx_path,
        test_image=args.test_image,
        confidence_threshold=args.confidence_threshold,
    )

    logger.info("-" * 60)
    logger.info("Validation Summary:")
    for key, value in results.items():
        logger.info("  %s: %s", key, value)

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Results saved to: %s", args.output_json)

    logger.info("=" * 60)


if __name__ == "__main__":
    main()
