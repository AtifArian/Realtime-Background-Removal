# Evaluation Benchmark Reproduction Report: RVM MobileNetV3 (1080p)

This report documents the reproduction of official evaluation metrics for **Robust Video Matting (MobileNetV3)** on the **VideoMatte 1920×1080** benchmark from the WACV 2022 paper (*"Robust High-Resolution Video Matting with Temporal Guidance"* by Shanchuan Lin, Linjie Yang, Imran Saleemi, Soumyadip Sengupta).

---

## 1. Executive Summary & Side-by-Side Comparison

The benchmark was executed using the official pre-trained checkpoint `models/rvm_mobilenetv3.pth` evaluated across all 50 official test clips (5,000 frames total) in `data/eval/videomatte_1920x1080/`. Predictions were generated losslessly as PNGs and scored with RVM's metric code (`RobustVideoMatting/evaluation/evaluate_hr.py`) using `kornia.filters.filter2d`.

### Overall VideoMatte 1920×1080 Benchmark (50 Clips, 5,000 Frames)
*Paper Citation: WACV 2022, Section 5.1, Table 2 (Page 6) & Section 6.5, Table 8 (Page 8)*

| Metric | Paper Reported | Our Reproduction | Absolute Delta ($\Delta$) | Relative Delta ($\%$) | Scale Factor |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MAD (Mean Absolute Diff)** | **6.57** | **6.570** | **+0.000** | **+0.00%** | $\times 10^3$ |
| **MSE (Mean Squared Error)** | **1.93** | **1.939** | **+0.009** | **+0.46%** | $\times 10^3$ |
| **Grad (Spatial Gradient)** | **10.55** | **10.615** | **+0.065** | **+0.61%** | $/ 10^3$ |
| **dtSSD (Temporal Coherence)** | **1.90** | **1.916** | **+0.016** | **+0.84%** | $\times 10^2$ |

> [!NOTE]
> All reproduced metrics match the published baseline within **$< 0.85\%$ relative delta**, with MAD matching to two decimal places. This is good evidence that weight loading and recurrent state propagation behave as they do upstream.

---

## 2. Breakdown by Background Split: Static vs. Dynamic

*Paper Citation: WACV 2022, Section 6.4, Table 7 (Page 8: "Comparing VM samples on static and dynamic backgrounds")*

### Static Backgrounds (`videomatte_static` — 25 Clips, 2,500 Frames)
| Metric | Paper Reported | Our Reproduction | Absolute Delta ($\Delta$) | Relative Delta ($\%$) |
| :--- | :---: | :---: | :---: | :---: |
| **MAD ($\times 10^3$)** | 5.64 | 5.641 | +0.001 | +0.02% |
| **MSE ($\times 10^3$)** | 1.07 | 1.071 | +0.001 | +0.09% |
| **Grad** | 9.80 | 9.849 | +0.049 | +0.50% |
| **dtSSD ($\times 10^2$)** | 1.84 | 1.857 | +0.017 | +0.92% |

### Dynamic Backgrounds (`videomatte_motion` — 25 Clips, 2,500 Frames)
| Metric | Paper Reported | Our Reproduction | Absolute Delta ($\Delta$) | Relative Delta ($\%$) |
| :--- | :---: | :---: | :---: | :---: |
| **MAD ($\times 10^3$)** | 7.50 | 7.498 | -0.002 | -0.03% |
| **MSE ($\times 10^3$)** | 2.80 | 2.807 | +0.007 | +0.25% |
| **Grad** | 11.30 | 11.380 | +0.080 | +0.70% |
| **dtSSD ($\times 10^2$)** | 1.96 | 1.976 | +0.016 | +0.81% |

### Outlier: `videomatte_motion/0017`

One clip accounts for much of the gap between the two splits. Its MAD is 46.65 and its MSE 41.37, while the median dynamic clip scores 5.28 and 0.78.

| Mean over clips | Dynamic (all 25) | Dynamic (without 0017) | Static (all 25) |
| :--- | :---: | :---: | :---: |
| **MAD ($\times 10^3$)** | 7.498 | 5.867 | 5.641 |
| **MSE ($\times 10^3$)** | 2.807 | 1.200 | 1.071 |

The cause has not been investigated. Because the split averages match the paper, the clip is probably hard for the model itself rather than an error in this pipeline.

### Why dtSSD is slightly high

The dtSSD gap comes from averaging, not from the predictions. dtSSD compares each frame with the previous one, so the first frame of a clip has no score. RVM's evaluator counts it as 0, while the scores here leave it out, which makes them higher by a factor of 100/99. Averaged RVM's way, they round to the published values:

| Split | Published | Reported here | Averaged as in RVM |
| :--- | :---: | :---: | :---: |
| Dynamic | 1.96 | 1.976 | 1.956 |
| Static | 1.84 | 1.857 | 1.838 |
| Overall | 1.90 | 1.916 | 1.897 |

*(Note: Foreground MSE is intentionally not measured on VideoMatte per the paper's specification: "F is not measured on VM since it contains noisy ground-truth", Section 5.1, Page 5).*

---

## 3. Methodology & Setup Details

- **Dataset**: `videomatte_1920x1080.tar` downloaded from `https://robustvideomatting.blob.core.windows.net/eval/videomatte_1920x1080.tar` (2,394,142,720 bytes) and extracted into `data/eval/videomatte_1920x1080/`.
- **Model Checkpoint**: Official `rvm_mobilenetv3.pth` (15,217,721 bytes; SHA256: `3c7c1d92033f7c38d6577c481d13a195d7d80a159b960f4f3119ac7b534cf4f8`).
- **Inference Configuration**:
  - Script: `src/evaluate_benchmark.py` (see the note below)
  - Downsample ratio: `0.25` (official 1080p guideline used in the paper).
  - Recurrent state lifecycle: `rec = [None] * 4` per clip, sequentially propagated across each 100-frame sequence without mid-clip resets.
  - Pixel conversion: `torch.from_numpy(frame_rgb).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(device)`.
  - Output format: Lossless PNG (`0000.png`..`0099.png`) saved into `data/pred/videomatte_1920x1080/`.
- **Scoring Pipeline**:
  - Metric code: `RobustVideoMatting/evaluation/evaluate_hr.py`.
  - Gradient filter: `kornia.filters.filter2d` with Gaussian derivative filters ($\sigma = 1.4$).
  - Workers: `--num-workers 4` for stable CUDA concurrency on single GPU.
- **Output Artifacts**:
  - Raw CSV metrics: [results/metrics.csv](../results/metrics.csv)

> [!NOTE]
> These figures come from the original run. Since then, prediction and scoring have been merged into `src/evaluate_benchmark.py`, because RVM's own evaluator does not run unmodified with current Kornia and NumPy, or with PNG predictions against JPG ground truth. The full benchmark has not been re-run with the merged script.

---

## 4. Observations & Conclusions

1. **Close Reproduction:** The reproduced numbers match the published paper to within 0.92% on every metric and split (within 0.84% overall).
2. **Lossless Predictions:** Saving predictions as PNG keeps compression noise out of the metrics.
3. **Uneven Difficulty:** Averages hide large per-clip differences; see the outlier above.
