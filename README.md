# Realtime Background Removal

Replace the background of a video of a person, with no green screen. The project runs the pretrained [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) (RVM, MobileNetV3) model on video files and composites the result onto any set of images or looping videos. It also reproduces RVM's published benchmark and compares the model with SAM 2.

**About "realtime":** RVM itself ran at 48 frames per second on a 720p file on an RTX 4080 SUPER. That covers decoding and inference, but not compositing or encoding, so a full run is slower. The tool works on files only and has no webcam or live preview mode.

## Results

**Benchmark reproduction.** VideoMatte 1920x1080, 50 clips, 5,000 frames. Lower is better.

| Metric | Published | Reproduced |
| :--- | ---: | ---: |
| MAD (x10^3) | 6.57 | 6.570 |
| MSE (x10^3) | 1.93 | 1.939 |
| Grad (/10^3) | 10.55 | 10.615 |
| dtSSD (x10^2) | 1.90 | 1.916 |

One clip, `videomatte_motion/0017`, is far harder than the rest: its MAD is 46.6, against a median of 5.3 for that split. See the [full report](report/eval_reproduction.md).

**RVM compared with SAM 2.1 Hiera-Tiny.** RVM predicts soft transparency for hair and motion blur, while SAM 2 predicts a hard mask and needs a prompt on the first frame.

| | RVM | SAM 2 |
| :--- | ---: | ---: |
| MAD, `motion/0000` (x10^3) | 4.440 | 5.772 |
| MAD, `static/0000` (x10^3) | 4.890 | 5.954 |
| Decode and inference speed, 720p clip | 48.4 fps | 8.5 fps |

This covers two benchmark clips and one test video, and SAM 2's speed is understated because it ran without the autocast setting its authors use. See the [comparison and its limits](report/sam2_comparison.md).

## Setup

You need Python 3.10 or newer and an NVIDIA GPU. The scripts stop with an error if CUDA is not available.

```bash
git clone https://github.com/AtifArian/Realtime-Background-Removal.git
cd Realtime-Background-Removal

python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
```

Install a CUDA build of PyTorch and Torchvision using the [official selector](https://pytorch.org/get-started/locally/), then the rest:

```bash
python -m pip install -r requirements.txt
```

Get the RVM code and weights. On Windows PowerShell, use `curl.exe` instead of `curl`.

```bash
git clone https://github.com/PeterL1n/RobustVideoMatting.git
curl -L -o models/rvm_mobilenetv3.pth https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3.pth
```

## Usage

```bash
python run.py                    # newest video in assets/
python run.py clip.mp4           # a path, or the name of a video in assets/
python run.py clip.mp4 --backgrounds assets/backgrounds/office.png --output-dir out
python run.py --help
```

Each run writes one MP4 per background, plus side-by-side comparison images of the first, middle and last frames, to `results/composite_<video-name>/`. Without `--backgrounds`, it uses everything in `assets/backgrounds/`.

**Downsample ratio.** `--downsample-ratio` sets the resolution RVM works at internally. The default of 0.5 was chosen on 720p footage; for 1080p, RVM's authors suggest 0.25 for portraits and 0.4 for full-body shots, and half those values for 4K. To compare ratios on your own video:

```bash
python src/downsample_sweep.py --video assets/clip.mp4
```

**Audio** is not copied to the output. To add it back with [FFmpeg](https://ffmpeg.org/):

```bash
ffmpeg -i results/composite_clip/composite_office.mp4 -i assets/clip.mp4 -map 0:v -map 1:a -c copy with_audio.mp4
```

## Reproducing the evaluation

Install the extra dependencies:

```bash
python -m pip install -r requirements-eval.txt
```

**VideoMatte benchmark.** Download [videomatte_1920x1080.tar](https://robustvideomatting.blob.core.windows.net/eval/videomatte_1920x1080.tar) (2.4 GB) and extract it into `data/eval/`. This command generates the predictions, scores them and overwrites `results/metrics.csv`:

```bash
python src/evaluate_benchmark.py
```

**SAM 2 comparison.** This needs the VideoMatte dataset and SAM 2:

```bash
git clone https://github.com/facebookresearch/sam2.git sam2_repo
python -m pip install --no-deps -e sam2_repo
curl -L -o models/sam2.1_hiera_tiny.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
python src/benchmark_sam2.py
```

It also needs the original 720p, 240-frame test clip at `assets/video.mp4`. That clip is not included, and the SAM 2 prompt coordinates in the script are specific to it. The script overwrites `report/sam2_comparison.md`.

**Tests** cover file matching, cropping and output checks. They need no GPU or model weights:

```bash
python -m pytest tests
```

## Repository layout

```text
run.py                      Command-line entry point
src/composite.py            Compositing pipeline
src/rvm.py                  Model loading and frame conversion, plus a visual check
src/downsample_sweep.py     Downsample ratio comparison
src/evaluate_benchmark.py   VideoMatte predictions and metrics
src/benchmark_sam2.py       RVM and SAM 2 comparison
tests/                      Tests
report/                     Benchmark reports and the recorded environment
results/metrics.csv         Per-clip benchmark scores
assets/backgrounds/         Default replacement backgrounds
```

## License and attribution

This repository does not have a license yet. RVM is GPL-3.0 and SAM 2 is Apache 2.0. See [LICENSES.md](LICENSES.md) for authors and links.
