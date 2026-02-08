#!/usr/bin/env python3
"""
Simplify an exported RF-DETR ONNX model.

Runs onnxsim constant folding and graph optimization on an already-exported
ONNX file. Use this when you exported without --simplify and want to
optimize the model afterwards.

Usage:
    python scripts/simplify.py output/inference_model.onnx
    python scripts/simplify.py model.onnx --output optimized_model.onnx
    python scripts/simplify.py model.onnx --force
    python scripts/simplify.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.export.simplifier import simplify_onnx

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
        help="Path to the ONNX model file to simplify",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for simplified model (default: <name>.sim.onnx)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite existing simplified file",
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("RF-DETR ONNX Model Simplification")
    logger.info("=" * 60)

    output_path = simplify_onnx(
        onnx_path=args.onnx_path,
        output_path=args.output,
        force=args.force,
    )

    logger.info("=" * 60)
    logger.info("Simplified model saved to: %s", output_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
