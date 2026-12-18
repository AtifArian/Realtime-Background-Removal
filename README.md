# Realtime Background Removal

An offline video human-matting pipeline based on **Robust Video Matting (RVM)** with a MobileNetV3 backbone. The project composites video frames onto static or animated backgrounds, generates sample comparison frames, and includes scripts for benchmark reproduction and RVM/SAM 2 comparison.

## Features

- Recurrent RVM inference with persistent frame state
- Static and looping-video background support
- GPU compositing with OpenCV
- Global `run.py` entry point with filename and path resolution
- Downsample-ratio and benchmark evaluation utilities
- Optional SAM 2.1 Hiera-Tiny comparison baseline

## Repository layout

```text
assets/backgrounds/     Static replacement backgrounds
models/                 Checkpoint download location
report/                 Benchmark and reproducibility reports
results/                Metrics and generated output directories
src/
  composite.py          Main compositing pipeline
  downsample_sweep.py   Downsample-ratio sweep
  generate_predictions.py
                        VideoMatte prediction generation
  evaluate_benchmark.py Benchmark metric evaluation
  benchmark_sam2.py     RVM vs. SAM 2 comparison
run.py                  User-facing CLI entry point
LICENSES.md             Third-party license and attribution notes
```

Model weights, input videos, datasets, external source repositories, and generated media are intentionally not committed.

## Requirements

- Python 3.10 or newer
- NVIDIA GPU and a compatible CUDA-enabled PyTorch build for GPU processing
- OpenCV, NumPy, PyTorch, TorchVision, Kornia, PyAV, and Matplotlib

The scripts can import CPU-only builds, but real-time throughput is not expected on CPU-only systems.

## Installation

```bash
git clone https://github.com/AtifArian/Realtime-Background-Removal.git
cd Realtime-Background-Removal

python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\Activate.ps1     # Windows PowerShell

python -m pip install --upgrade pip
python -m pip install torch torchvision opencv-python numpy kornia av \
  hydra-core iopath matplotlib pandas openpyxl
```

For a CUDA-specific PyTorch build, install it using the command from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) instead of the generic command above.

## Download the RVM checkpoint

Clone the RVM reference repository and download the official MobileNetV3 checkpoint:

```bash
git clone https://github.com/PeterL1n/RobustVideoMatting.git RobustVideoMatting
curl -L -o models/rvm_mobilenetv3.pth \
  https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3.pth
```

On Windows PowerShell, use `Invoke-WebRequest` in place of `curl` if it resolves to a different command.

## Basic usage

Place an input video in `assets/`, or pass a file explicitly:

```bash
python run.py
python run.py assets/video.mp4
python run.py "/path/to/my input video.mp4"
```

The CLI searches the repository assets directory, the current directory, and the repository root. It also accepts a filename or stem and may resolve close matches.

Useful options:

```bash
python run.py assets/video.mp4 \
  --downsample-ratio 0.50 \
  --output-dir results/my_composite \
  --checkpoint models/rvm_mobilenetv3.pth
```

Run `python run.py --help` for the complete forwarded CLI options.

By default, compositing uses the background files in `assets/backgrounds/`. Output is written to `results/composite_<video-name>/`, including per-background MP4 videos and comparison PNG frames.

## Downsample sweep

Compare inference ratios on a local video:

```bash
python src/downsample_sweep.py \
  --video assets/video.mp4 \
  --output results/downsample_sweep.png
```

The script's default ratio sweep is `[0.25, 0.375, 0.50, 0.60]`.

## SAM 2 comparison

The comparison is optional. Clone SAM 2 and install it in editable mode:

```bash
git clone https://github.com/facebookresearch/sam2.git sam2_repo
python -m pip install --no-deps -e sam2_repo
curl -L -o models/sam2.1_hiera_tiny.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

Verify prompts and run the comparison:

```bash
python src/benchmark_sam2.py --verify-prompt-only
python src/benchmark_sam2.py
```

The scripts expect locally available test frames and model assets; outputs are written under `results/`.

## VideoMatte reproduction

Download the official 1920x1080 VideoMatte evaluation dataset and extract it below `data/eval/`. Generate predictions and evaluate them using the RVM repository:

```bash
python src/generate_predictions.py \
  --checkpoint models/rvm_mobilenetv3.pth \
  --eval-dir data/eval/videomatte_1920x1080 \
  --pred-dir data/pred/videomatte_1920x1080 \
  --downsample-ratio 0.25

python RobustVideoMatting/evaluation/evaluate_hr.py \
  --pred-dir data/pred/videomatte_1920x1080 \
  --true-dir data/eval/videomatte_1920x1080 \
  --save-dir results \
  --num-workers 4
```

See [`report/eval_reproduction.md`](report/eval_reproduction.md) and [`report/reproducibility_log.md`](report/reproducibility_log.md) for the reported setup, methodology, and reproduced metrics.

## Results summary

The official 50-clip, 5,000-frame VideoMatte 1080p reproduction reported:

| Metric | Published | Reproduced |
| :--- | ---: | ---: |
| MAD (x10^3) | 6.57 | 6.570 |
| MSE (x10^3) | 1.93 | 1.939 |
| Grad (/10^3) | 10.55 | 10.615 |
| dtSSD (x10^2) | 1.90 | 1.916 |

These figures are specific to the evaluation recorded in [`report/eval_reproduction.md`](report/eval_reproduction.md). Hardware and container throughput vary by machine and file format.

## License and attribution

This repository has not yet declared a top-level license. Third-party RVM and SAM 2 components retain their upstream terms. See [`LICENSES.md`](LICENSES.md) for attribution and links.
