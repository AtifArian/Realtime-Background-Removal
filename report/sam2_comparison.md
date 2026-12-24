# Baseline Comparison: RVM MobileNetV3 vs. Meta SAM 2 (Hiera-Tiny)

This report evaluates Meta's **Segment Anything Model 2 (SAM 2)** as an external baseline comparison against **Robust Video Matting (RVM MobileNetV3)**, addressing evaluation slot **E6: RVM vs. defined baseline(s)**.

---

## 1. Architectural & Task Formulation Differences

| Attribute | RVM (MobileNetV3) | SAM 2 (Hiera-Tiny) |
| :--- | :--- | :--- |
| **Target Task** | Video Matting (Continuous Alpha $\boldsymbol{\alpha} \in [0, 1]$) | Video Segmentation (Binary Mask $\mathbf{M} \in \{0, 1\}$) |
| **Interaction** | **Zero-interaction (Fully Automatic)** | **Interactive Prompting Required (Frame 0 Points/Box)** |
| **Recurrent Memory** | ConvGRU / GRU spatial-temporal recurrent states | Memory Bank & Memory Attention over past frames |
| **Model Footprint** | ~3.7M parameters (~14 MB checkpoint) | ~38.9M parameters (~150 MB checkpoint) |
| **Hardware Demands** | Ultra-lightweight, mobile/edge optimized | Higher memory bandwidth and VRAM demands |

---

## 2. Quantitative Accuracy on VideoMatte 1080p Benchmark

Scored using the exact reproduction metric functions (`MetricMAD`, `MetricMSE`) from the VideoMatte benchmark suite against ground-truth alpha (`pha`). Prompts were computed programmatically from ground-truth alpha centroid (`alpha > 0.5`).

| Dataset / Clip | Metric | RVM MobileNetV3 (Matting) | SAM 2 Hiera-Tiny (Segmentation) | Error Difference |
| :--- | :--- | :--- | :--- | :--- |
| **videomatte_motion/0000** | **MAD ($\times 10^3$)** | 4.440 | 5.772 | +1.331 (+30.0%) |
| | **MSE ($\times 10^3$)** | 0.410 | 1.815 | +1.405 (+342.8%) |
| **videomatte_static/0000** | **MAD ($\times 10^3$)** | 4.890 | 5.954 | +1.064 (+21.8%) |
| | **MSE ($\times 10^3$)** | 0.639 | 1.869 | +1.230 (+192.6%) |

> [!IMPORTANT]
> **Why SAM 2 incurs higher MAD/MSE on matting benchmarks:** SAM 2 is fundamentally an object segmentation model designed to output a binary decision boundary (in or out). Human boundaries in real video contain fractional alpha transitions (semi-transparent flyaway hair, motion-blurred fingers, edge antialiasing). Forcing these fractional values into hard 0/1 steps unavoidably incurs high MAD and MSE against ground truth.

---

## 3. Offline Throughput & Timing Reconciliation

> [!NOTE]
> All throughput metrics denote **offline file-to-file processing speed** (disk decode -> GPU inference -> host memory), **NOT live camera-to-screen performance**. SAM 2 includes one-time frame 0 prompt conditioning.
>
> **Limits of this run:** SAM 2 ran without the bfloat16 autocast its documentation uses, so its speed here is understated: in a short test on an RTX 3060, autocast raised it from about 3.3 to 6.9 fps. RVM speed was not measured on the VideoMatte clips. `src/benchmark_sam2.py` now does both, but these figures have not been regenerated. Accuracy covers only two clips, and SAM 2 was prompted with a box taken from the ground truth.

| Video Clip | Resolution | Frame Count | RVM MobileNetV3 Speed | SAM 2 Hiera-Tiny Propagation Speed | SAM 2 Total Evaluation Speed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `assets/video.mp4` | 1280x720 | 240 frames | **48.4 fps** (4.96s) | **8.5 fps** (28.23s) | **8.5 fps** (28.23s) |
| `videomatte_motion/0000` | 1920x1080 | 100 frames | not measured | **8.0 fps** (12.46s) | **7.6 fps** (13.19s) |
| `videomatte_static/0000` | 1920x1080 | 100 frames | not measured | **8.0 fps** (12.49s) | **7.6 fps** (13.20s) |

### Comprehensive Stage Breakdown:

- **Stage 0 (Models Loading & CUDA Setup):** 0.629 s
- **Stage 1 (video.mp4 Frame Extraction):** 0.784 s (306.1 decode fps)
- **Stage 2 (video.mp4 SAM 2 Propagation):** 28.233 s (8.5 offline frames/sec)
- **Stage 3 (video.mp4 RVM MobileNetV3 Pass):** **4.960 s (48.4 offline frames/sec)**
- **Stage 4 (Comparison Strips & Zoom Render):** 0.348 s (4x PNG strips rendered)
- **Stage 5a (VideoMatte 2-Clip SAM 2 Propagation):** **24.950 s (8.0 offline frames/sec across 200 frames)**
- **Stage 5b (VideoMatte GT Load & MAD/MSE Scoring):** **1.442 s (138.7 frames/sec disk load & metric math)**
  - **Stage 5 Total (VideoMatte 2-Clip Pipeline):** **26.392 s** (7.58 end-to-end fps)
- **Stage 6 (Residual Python Runtime & Disk IO):** 0.028 s
- **Total Wall Clock Time:** **61.375 s**

---

## 4. Visual Edge Diagnostic Comparison (`assets/video.mp4`)

Visual artifacts saved to `results/sam2_comparison/`:
- `comparison_frame_000.png` (First Frame)
- `comparison_frame_120.png` (Middle Frame - Fast Motion)
- `comparison_frame_239.png` (Last Frame)
- `edge_detail_zoom.png` (Raw Mask Edge vs. Continuous Alpha Close-up)

### Visual Findings:
1. **Hair Strands:** RVM's soft alpha blends individual flyaway hairs seamlessly against white without edge halos. SAM 2's binary mask creates a step-function jagged boundary around the hair silhouette.
2. **Motion Blur:** During rapid hand gesturing (Frame 120), RVM preserves transparency through fingers, whereas SAM 2 must pick a sharp binary boundary, causing clipping or thickening of moving limbs.
3. **Operational Utility:** RVM is completely autonomous (drop video in, process immediately), whereas SAM 2 requires upfront human-in-the-loop prompt engineering to define the subject of interest.
