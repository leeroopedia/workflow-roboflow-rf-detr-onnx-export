"""
Load RF-DETR models by size variant.

Provides a unified interface for instantiating any RF-DETR model size
(Nano, Small, Medium, Base, Large) with optional custom weights.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

MODEL_SIZES = {
    "nano": {
        "class_name": "RFDETRNano",
        "resolution": 384,
        "description": "Lightweight model for edge deployment",
    },
    "small": {
        "class_name": "RFDETRSmall",
        "resolution": 512,
        "description": "Compact model with good accuracy",
    },
    "medium": {
        "class_name": "RFDETRMedium",
        "resolution": 576,
        "description": "Balanced model for general use",
    },
    "base": {
        "class_name": "RFDETRBase",
        "resolution": 560,
        "description": "Default model (29M parameters)",
    },
    "large": {
        "class_name": "RFDETRLarge",
        "resolution": 704,
        "description": "Highest accuracy model",
    },
}


def load_model(
    size: str = "base",
    weights: Optional[str] = None,
    num_classes: int = 90,
):
    """Load an RF-DETR model by size variant.

    Args:
        size: Model size variant. One of: nano, small, medium, base, large.
        weights: Path to a trained checkpoint file. If None, uses the default
            pretrained COCO weights for the selected size.
        num_classes: Number of object classes. Defaults to 90 (COCO).

    Returns:
        An initialized RFDETR model instance.

    Raises:
        ValueError: If the specified size is not recognized.
        ImportError: If the rfdetr package is not installed.
    """
    size = size.lower()
    if size not in MODEL_SIZES:
        raise ValueError(
            f"Unknown model size '{size}'. Choose from: {list(MODEL_SIZES.keys())}"
        )

    info = MODEL_SIZES[size]
    logger.info(
        "Loading RF-DETR %s (%s, resolution=%d)",
        size, info["description"], info["resolution"],
    )

    try:
        import rfdetr
    except ImportError:
        raise ImportError(
            "The rfdetr package is required. Install it with: pip install rfdetr"
        )

    # Dynamically get the model class from rfdetr
    model_cls = getattr(rfdetr, info["class_name"])

    kwargs = {"num_classes": num_classes}
    if weights is not None:
        kwargs["pretrain_weights"] = weights

    model = model_cls(**kwargs)
    logger.info("Model loaded successfully on device: %s", model.model.device)
    return model
