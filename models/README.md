# Model Weights Directory

This directory holds the pre-trained neural network weights for video matting inference.

## Important: Do Not Commit Model Weights
- Pretrained checkpoint files (such as `*.pth`, `*.pt`, `*.onnx`) are **large binaries** and must **not** be committed to version control.
- Model checkpoints are governed by upstream licensing terms (Robust Video Matting is licensed under GPL-3.0).
- This directory is configured in `.gitignore` to prevent accidental commits of binary weights.

## Checkpoints

### 1. Robust Video Matting (MobileNetV3 Variant)
- **File**: `rvm_mobilenetv3.pth`
- **Source**: Official GitHub Release v1.0.0
- **URL**: `https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3.pth`
- **Architecture**: MobileNetV3 backbone + deep-guided filter refiner with ConvGRU recurrent states.
- **Recommended Usage**: Real-time video human matting, portrait downsample ratio `0.25` for 1080p.
