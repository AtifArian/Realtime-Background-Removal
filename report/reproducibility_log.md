# Systems & Environment Reproducibility Log

This document records the exact runtime environment, hardware specifications, and installed dependency versions for reproducible execution of the Robust Video Matting (RVM) systems study.

## Hardware Environment
- **Host OS**: Microsoft Windows 11 Pro (Windows-11-10.0.26200-SP0, 64-bit AMD64)
- **GPU Model**: NVIDIA GeForce RTX 4080 SUPER
- **CUDA Capability**: CUDA 12.6
- **cuDNN Version**: 9.1.0 (internal build: 91002)

## Python Runtime & Core Libraries
- **Python Interpreter**: Python 3.12.3 (`tags/v3.12.3:f6650f9`, Apr 9 2024, MSC v.1938 64-bit)
- **PyTorch (`torch`)**: `2.14.0+cu126` (CUDA acceleration active: `torch.cuda.is_available() == True`)
- **Torchvision (`torchvision`)**: `0.29.0+cu126`
- **OpenCV (`cv2` / `opencv-python`)**: `5.0.0`

## Supporting Packages
- **NumPy (`numpy`)**: `2.5.2`
- **PyAV (`av`)**: `18.1.0`
- **TQDM (`tqdm`)**: `4.70.1`
- **PIMS (`pims`)**: `0.7`
- **Matplotlib (`matplotlib`)**: `3.11.2`
- **Scikit-Image (`skimage`)**: `0.26.0`

## Version Pinning & Compatibility Notes
- **PyTorch Versioning**: Upstream RVM's `requirements_inference.txt` historically pinned `torch==1.9.0`. For this project, we are intentionally using a modern PyTorch 2.x stack with CUDA 12.6 on Ada Lovelace architecture (RTX 4080 SUPER). All forward inference passes and recurrent state operations operate cleanly under this current environment without legacy code modifications.
- **Model Checkpoint**: Official `rvm_mobilenetv3.pth` loaded directly from `models/`:
  - **File Size**: `15,217,721` bytes (14.51 MB)
  - **SHA256**: `3c7c1d92033f7c38d6577c481d13a195d7d80a159b960f4f3119ac7b534cf4f8`
