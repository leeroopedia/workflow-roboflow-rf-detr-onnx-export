# RF-DETR ONNX Export

> Export trained RF-DETR object detection models to ONNX format for production deployment with ONNX Runtime, TensorRT, or OpenVINO.

## Overview

### What is this?

This workflow converts a PyTorch [RF-DETR](https://github.com/roboflow/rf-detr) object detection model into the ONNX (Open Neural Network Exchange) format. ONNX is a standard format that allows you to run your model with any compatible inference engine, independent of PyTorch.

### Why use this?

Training a model in PyTorch is convenient, but deploying it in production often requires a different runtime:

- **ONNX Runtime** for cross-platform CPU/GPU inference
- **TensorRT** for optimized NVIDIA GPU inference
- **OpenVINO** for Intel hardware acceleration
- **Mobile/edge runtimes** for on-device deployment

Without this workflow, you would need to manually handle model preparation, dummy input generation, opset compatibility, and graph simplification. This project wraps the entire pipeline into a single configurable command.

### When to use this?

Use this workflow when you have a trained RF-DETR model (pretrained COCO or custom fine-tuned) and need to:

- Deploy to production environments outside PyTorch
- Serve the model via ONNX Runtime for lower latency
- Convert to TensorRT for GPU-optimized inference
- Run on edge devices or mobile platforms
- Integrate into non-Python inference pipelines

**Example use cases:**
- Export a COCO-pretrained RF-DETR Base model for serving with ONNX Runtime
- Convert a fine-tuned custom object detector to ONNX for edge deployment
- Export just the backbone for use in a custom feature extraction pipeline

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended for faster export; CPU works but is slower)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-roboflow-rf-detr-onnx-export.git
cd workflow-roboflow-rf-detr-onnx-export
pip install -r requirements.txt
```

### Basic Usage

```bash
# Export the default RF-DETR Base model with COCO pretrained weights
python scripts/export.py

# Export with simplification enabled
python scripts/export.py --simplify

# Export a specific model size
python scripts/export.py --model-size large

# Export a fine-tuned model
python scripts/export.py --weights path/to/checkpoint.pth --num-classes 5
```

---

## Project Structure

```
workflow-roboflow-rf-detr-onnx-export/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml           # Default export configuration
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py          # RF-DETR model loading by size variant
│   ├── export/
│   │   ├── __init__.py
│   │   ├── exporter.py        # ONNX export via torch.onnx.export
│   │   └── simplifier.py      # Graph simplification with onnxsim
│   └── validation/
│       ├── __init__.py
│       └── validator.py        # ONNX Runtime inference validation
├── scripts/
│   ├── export.py              # Main entry point: load -> export -> validate
│   ├── simplify.py            # Standalone simplification of an ONNX file
│   └── validate.py            # Standalone validation of an ONNX file
└── .gitignore
```

**Why this structure?** The workflow has three distinct stages (load model, export, validate) that map naturally to separate modules. The `scripts/` directory provides entry points for both the full pipeline and individual stages, so users can run the complete workflow or just the part they need.

---

## Configuration

All parameters can be set via the YAML config file, command-line arguments, or both. CLI arguments override config file values.

### Config File

Edit `config/default.yaml` to change defaults:

```yaml
model:
  size: "base"          # nano, small, medium, base, large
  weights: null         # path to checkpoint (null = pretrained COCO)
  num_classes: 90

export:
  output_dir: "output"
  opset_version: 17
  batch_size: 1
  input_shape: null     # [height, width] - must be divisible by 14
  backbone_only: false

simplify:
  enabled: false
  force: false

validation:
  enabled: true
  test_image: null
  confidence_threshold: 0.5
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.size` | Model variant: nano (384px), small (512px), medium (576px), base (560px), large (704px) | `base` |
| `model.weights` | Path to trained checkpoint. `null` uses default COCO pretrained weights | `null` |
| `model.num_classes` | Number of detection classes (90 for COCO) | `90` |
| `export.opset_version` | ONNX opset version. Higher versions support more operations | `17` |
| `export.input_shape` | Custom `[H, W]` input resolution. Dimensions must be divisible by 14 | Model default |
| `export.backbone_only` | Export only the backbone feature extractor | `false` |
| `simplify.enabled` | Run onnxsim graph simplification after export | `false` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Install dependencies

```bash
pip install -r requirements.txt
```

This installs `rfdetr` (which includes PyTorch and the model code) plus ONNX tools (`onnx`, `onnxsim`, `onnxruntime`).

#### 2. Export the model

```bash
# Default: RF-DETR Base, COCO weights, opset 17
python scripts/export.py
```

The exported model is saved to `output/inference_model.onnx`.

**ONNX model inputs and outputs:**
- **Input:** `input` - float32 tensor of shape `(batch, 3, height, width)`, ImageNet-normalized
- **Outputs:** `dets` - bounding boxes `(batch, num_queries, 4)` in cxcywh format, `labels` - class logits `(batch, num_queries, num_classes)`

#### 3. (Optional) Simplify the model

Simplification folds constants, removes redundant nodes, and can improve runtime compatibility:

```bash
# During export
python scripts/export.py --simplify

# Or as a separate step on an existing ONNX file
python scripts/simplify.py output/inference_model.onnx
```

#### 4. Validate the exported model

Validation runs ONNX Runtime inference and checks output shapes:

```bash
# Included in the export script by default
python scripts/export.py

# Or standalone validation
python scripts/validate.py output/inference_model.onnx
python scripts/validate.py output/inference_model.onnx --test-image photo.jpg
```

### Advanced Options

```bash
# Export with custom input resolution (must be divisible by 14)
python scripts/export.py --input-shape 672 672

# Export backbone only for custom pipelines
python scripts/export.py --backbone-only

# Export with batch size > 1
python scripts/export.py --batch-size 4

# Skip validation
python scripts/export.py --no-validate

# Use a custom config file
python scripts/export.py --config my_config.yaml

# Save validation results as JSON
python scripts/validate.py output/inference_model.onnx --output-json results.json
```

### Model Sizes

| Size | Resolution | Parameters | Use Case |
|------|-----------|------------|----------|
| `nano` | 384x384 | ~3M | Edge/mobile deployment |
| `small` | 512x512 | ~15M | Balanced speed/accuracy |
| `medium` | 576x576 | ~22M | General purpose |
| `base` | 560x560 | ~29M | Default, good accuracy |
| `large` | 704x704 | ~85M | Maximum accuracy |

---

## Running an Exported Model

After export, use ONNX Runtime to run inference:

```python
import numpy as np
import onnxruntime as ort
from PIL import Image

# Load model
session = ort.InferenceSession("output/inference_model.onnx")

# Preprocess image (resize, normalize with ImageNet stats, NCHW format)
image = Image.open("photo.jpg").convert("RGB")
image = image.resize((560, 560))
img = np.array(image, dtype=np.float32) / 255.0
img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
img = np.transpose(img, (2, 0, 1))[np.newaxis]  # HWC -> NCHW

# Run inference
dets, labels = session.run(None, {"input": img.astype(np.float32)})

# Post-process: apply sigmoid to logits, threshold
scores = 1.0 / (1.0 + np.exp(-labels))
max_scores = scores.max(axis=-1)
```

---

## References

- [RF-DETR GitHub Repository](https://github.com/roboflow/rf-detr)
- [RF-DETR Export Documentation](https://rfdetr.roboflow.com/learn/export/)
- [ONNX Runtime Documentation](https://onnxruntime.ai/)
- [onnxsim - ONNX Simplifier](https://github.com/daquexian/onnx-simplifier)

---

## License

This workflow project is provided under the Apache License 2.0. The RF-DETR model weights and core library are subject to their own licensing terms - see the [RF-DETR repository](https://github.com/roboflow/rf-detr) for details.
