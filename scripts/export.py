#!/usr/bin/env python3
"""
Export an RF-DETR model to ONNX format.

Usage:
    python scripts/export.py
    python scripts/export.py --config config/default.yaml
    python scripts/export.py --model-size base --output-dir output --simplify
    python scripts/export.py --weights path/to/checkpoint.pth --num-classes 5
    python scripts/export.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.loader import load_model, MODEL_SIZES
from src.export.exporter import export_to_onnx
from src.validation.validator import validate_onnx_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML configuration file (default: config/default.yaml)",
    )

    # Model arguments
    model_group = parser.add_argument_group("Model")
    model_group.add_argument(
        "--model-size", type=str, default=None,
        choices=list(MODEL_SIZES.keys()),
        help="Model size variant (default: base)",
    )
    model_group.add_argument(
        "--weights", type=str, default=None,
        help="Path to trained checkpoint file",
    )
    model_group.add_argument(
        "--num-classes", type=int, default=None,
        help="Number of object classes (default: 90 for COCO)",
    )

    # Export arguments
    export_group = parser.add_argument_group("Export")
    export_group.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for ONNX files (default: output)",
    )
    export_group.add_argument(
        "--opset-version", type=int, default=None,
        help="ONNX opset version (default: 17)",
    )
    export_group.add_argument(
        "--batch-size", type=int, default=None,
        help="Batch size for exported model (default: 1)",
    )
    export_group.add_argument(
        "--input-shape", type=int, nargs=2, default=None,
        metavar=("HEIGHT", "WIDTH"),
        help="Custom input shape, must be divisible by 14",
    )
    export_group.add_argument(
        "--backbone-only", action="store_true", default=None,
        help="Export only the backbone feature extractor",
    )
    export_group.add_argument(
        "--simplify", action="store_true", default=None,
        help="Run ONNX graph simplification after export",
    )
    export_group.add_argument(
        "--force", action="store_true", default=None,
        help="Overwrite existing simplified file",
    )
    export_group.add_argument(
        "--verbose", action="store_true", default=None,
        help="Print verbose export logs",
    )

    # Validation arguments
    val_group = parser.add_argument_group("Validation")
    val_group.add_argument(
        "--validate", action="store_true", default=None,
        help="Run ONNX Runtime validation after export",
    )
    val_group.add_argument(
        "--test-image", type=str, default=None,
        help="Path to test image for validation",
    )
    val_group.add_argument(
        "--confidence-threshold", type=float, default=None,
        help="Confidence threshold for validation (default: 0.5)",
    )
    val_group.add_argument(
        "--no-validate", action="store_true",
        help="Skip ONNX Runtime validation",
    )

    args = parser.parse_args()

    # Load config file (CLI args override config values)
    config = {}
    config_path = args.config
    if config_path is None:
        default_config = Path(__file__).resolve().parent.parent / "config" / "default.yaml"
        if default_config.exists():
            config_path = str(default_config)

    if config_path is not None:
        logger.info("Loading config from: %s", config_path)
        config = load_config(config_path)

    # Resolve parameters: CLI args > config file > defaults
    model_cfg = config.get("model", {})
    export_cfg = config.get("export", {})
    simplify_cfg = config.get("simplify", {})
    val_cfg = config.get("validation", {})

    model_size = args.model_size or model_cfg.get("size", "base")
    weights = args.weights or model_cfg.get("weights")
    num_classes = args.num_classes or model_cfg.get("num_classes", 90)

    output_dir = args.output_dir or export_cfg.get("output_dir", "output")
    opset_version = args.opset_version or export_cfg.get("opset_version", 17)
    batch_size = args.batch_size or export_cfg.get("batch_size", 1)
    input_shape = args.input_shape or export_cfg.get("input_shape")
    backbone_only = args.backbone_only if args.backbone_only else export_cfg.get("backbone_only", False)
    verbose = args.verbose if args.verbose else export_cfg.get("verbose", True)

    do_simplify = args.simplify if args.simplify else simplify_cfg.get("enabled", False)
    force = args.force if args.force else simplify_cfg.get("force", False)

    if args.no_validate:
        do_validate = False
    elif args.validate is not None:
        do_validate = args.validate
    else:
        do_validate = val_cfg.get("enabled", True)

    test_image = args.test_image or val_cfg.get("test_image")
    confidence_threshold = args.confidence_threshold or val_cfg.get("confidence_threshold", 0.5)

    if input_shape is not None:
        input_shape = tuple(input_shape)

    # ---- Step 1: Load Model ----
    logger.info("=" * 60)
    logger.info("RF-DETR ONNX Export")
    logger.info("=" * 60)

    model = load_model(
        size=model_size,
        weights=weights,
        num_classes=num_classes,
    )

    # ---- Step 2: Export to ONNX ----
    onnx_file = export_to_onnx(
        model=model,
        output_dir=output_dir,
        opset_version=opset_version,
        verbose=verbose,
        batch_size=batch_size,
        input_shape=input_shape,
        backbone_only=backbone_only,
        simplify=do_simplify,
        force=force,
    )

    logger.info("Exported ONNX model: %s", onnx_file)

    # ---- Step 3: Validate ----
    if do_validate:
        logger.info("-" * 60)
        logger.info("Running ONNX Runtime validation...")
        results = validate_onnx_model(
            onnx_path=str(onnx_file),
            test_image=test_image,
            confidence_threshold=confidence_threshold,
        )

        logger.info("Validation results:")
        for key, value in results.items():
            logger.info("  %s: %s", key, value)

    logger.info("=" * 60)
    logger.info("Export complete! ONNX model saved to: %s", onnx_file)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
