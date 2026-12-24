"""
Benchmark Evaluation Script for Robust Video Matting (RVM MobileNetV3).

Evaluates the official pretrained RVM MobileNetV3 checkpoint on the VideoMatte
1920x1080 benchmark (videomatte_motion and videomatte_static, 50 clips total).

Workflow:
1. Generates lossless PNG alpha predictions for all 50 clips with persistent recurrent states.
2. Pairs predictions with ground truth by frame name, whatever the image extension.
3. Computes official high-resolution metrics:
   - pha_mad (MAD scaled by 1e3)
   - pha_mse (MSE scaled by 1e3)
   - pha_grad (Gaussian gradient difference / 1000)
   - pha_dtssd (Temporal derivative difference scaled by 1e2)
4. Saves per-clip metrics and averages to results/metrics.csv.

The metric classes are RVM's own (RobustVideoMatting/evaluation/evaluate_hr.py). Its command-line
evaluator is not used: it needs identical prediction and ground-truth extensions.
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

# Ensure reference repository is accessible
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
RVM_REPO_DIR = PROJECT_ROOT / "RobustVideoMatting"
if str(RVM_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(RVM_REPO_DIR))

from src.rvm import frame_to_tensor, load_model  # noqa: E402

IMAGE_EXTS = {".jpg", ".png"}


def pair_by_stem(pred_dir: Path, true_dir: Path) -> List[Tuple[Path, Path]]:
    """Pair PNG predictions with ground-truth images by file stem, in frame order."""
    preds = {p.stem: p for p in pred_dir.glob("*.png")}
    trues = {p.stem: p for p in true_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    unmatched = sorted(preds.keys() ^ trues.keys())
    if unmatched or not trues:
        raise FileNotFoundError(
            f"Predictions in {pred_dir} do not match ground truth in {true_dir}. Unmatched frames: {unmatched[:5]}"
        )
    return [(preds[stem], trues[stem]) for stem in sorted(trues)]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run RVM MobileNetV3 evaluation on VideoMatte 1920x1080 benchmark."
    )
    parser.add_argument(
        "--eval-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "eval" / "videomatte_1920x1080"),
        help="Path to extracted videomatte_1920x1080 dataset.",
    )
    parser.add_argument(
        "--pred-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "pred" / "videomatte_1920x1080"),
        help="Path to output predicted alpha mattes.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "models" / "rvm_mobilenetv3.pth"),
        help="Path to model checkpoint.",
    )
    parser.add_argument(
        "--downsample-ratio",
        type=float,
        default=0.25,
        help="Downsample ratio (0.25 is official 1080p guideline used in paper).",
    )
    parser.add_argument(
        "--metrics-csv",
        type=str,
        default=str(PROJECT_ROOT / "results" / "metrics.csv"),
        help="Path to output raw metrics CSV.",
    )
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Skip prediction generation if predictions already exist on disk.",
    )
    return parser.parse_args()


def generate_predictions(model, eval_dir: Path, pred_dir: Path, downsample_ratio: float, device: torch.device):
    """Generate alpha predictions for all clips in videomatte_motion and videomatte_static."""
    datasets = ["videomatte_motion", "videomatte_static"]
    total_clips = 0
    for ds in datasets:
        ds_path = eval_dir / ds
        if ds_path.is_dir():
            total_clips += len([c for c in ds_path.iterdir() if c.is_dir()])

    print(f"\n[Phase 1/2] Generating predictions for {total_clips} clips across {datasets}...")
    print(f"Downsample ratio: {downsample_ratio} | Device: {device}\n")

    with torch.inference_mode():
        for ds in datasets:
            ds_path = eval_dir / ds
            if not ds_path.is_dir():
                print(f"Warning: {ds_path} not found, skipping.")
                continue

            clips = sorted([c for c in ds_path.iterdir() if c.is_dir()])
            for clip in tqdm(clips, desc=f"Predicting {ds}"):
                com_dir = clip / "com"
                out_pha_dir = pred_dir / ds / clip.name / "pha"
                out_pha_dir.mkdir(parents=True, exist_ok=True)

                framenames = sorted([f.name for f in com_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS])
                out_paths = [out_pha_dir / f"{Path(fname).stem}.png" for fname in framenames]

                # Check if all frames already exist
                if all(p.exists() for p in out_paths):
                    continue

                rec = [None] * 4  # Reset recurrent states at the start of each clip
                for fname, out_path in zip(framenames, out_paths):
                    frame_path = com_dir / fname
                    frame_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
                    if frame_bgr is None:
                        raise IOError(f"Could not read frame {frame_path}")

                    src = frame_to_tensor(frame_bgr, device)

                    # Model forward pass
                    fgr, pha, *rec = model(src, *rec, downsample_ratio=downsample_ratio)

                    # Lossless PNG, so that compression does not affect the metrics
                    pha_hw = (pha[0, 0].clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
                    cv2.imwrite(str(out_path), pha_hw)

    print("\n[OK] Prediction generation complete!")


def evaluate_predictions(eval_dir: Path, pred_dir: Path, metrics_csv: Path, device: torch.device):
    """Compute official metrics (MAD, MSE, Grad, dtSSD) on generated predictions."""
    import kornia

    # RVM's gradient metric uses two names that current kornia and NumPy have removed
    if not hasattr(kornia.filters, "filter2D"):
        kornia.filters.filter2D = kornia.filters.filter2d
    if not hasattr(np, "int"):
        np.int = int
    from evaluation.evaluate_hr import MetricMAD, MetricMSE, MetricGRAD, MetricDTSSD  # type: ignore

    datasets = ["videomatte_motion", "videomatte_static"]

    mad_metric = MetricMAD()
    mse_metric = MetricMSE()
    grad_metric = MetricGRAD()
    dtssd_metric = MetricDTSSD()

    print(f"\n[Phase 2/2] Evaluating metrics against ground-truth in {eval_dir}...")

    results = []

    for ds in datasets:
        ds_pred_path = pred_dir / ds
        ds_true_path = eval_dir / ds
        if not ds_pred_path.is_dir():
            continue

        clips = sorted([c.name for c in ds_pred_path.iterdir() if c.is_dir()])
        for clip in tqdm(clips, desc=f"Evaluating {ds}"):
            pred_pha_dir = ds_pred_path / clip / "pha"
            true_pha_dir = ds_true_path / clip / "pha"

            pairs = pair_by_stem(pred_pha_dir, true_pha_dir)

            clip_mad = []
            clip_mse = []
            clip_grad = []
            clip_dtssd = []

            pred_pha_tm1 = None
            true_pha_tm1 = None

            for i, (pred_path, true_path) in enumerate(pairs):
                true_img = cv2.imread(str(true_path), cv2.IMREAD_GRAYSCALE)
                pred_img = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)

                if true_img is None or pred_img is None:
                    raise IOError(f"Failed to read pha image for {ds}/{clip}/{pred_path.stem}")

                true_pha = torch.from_numpy(true_img).to(device).float().div(255.0)
                pred_pha = torch.from_numpy(pred_img).to(device).float().div(255.0)

                clip_mad.append(mad_metric(pred_pha, true_pha).item())
                clip_mse.append(mse_metric(pred_pha, true_pha).item())
                clip_grad.append(grad_metric(pred_pha, true_pha).item())

                if i == 0:
                    clip_dtssd.append(0.0)
                else:
                    clip_dtssd.append(dtssd_metric(pred_pha, pred_pha_tm1, true_pha, true_pha_tm1).item())

                pred_pha_tm1 = pred_pha
                true_pha_tm1 = true_pha

            # The first frame has no predecessor, so it is left out of the mean. RVM's evaluator
            # counts it as 0 instead, which makes its dtSSD 1% lower on 100-frame clips.
            dtssd_valid = clip_dtssd[1:] if len(clip_dtssd) > 1 else [0.0]

            results.append({
                "dataset": ds,
                "clip": clip,
                "pha_mad": float(np.mean(clip_mad)),
                "pha_mse": float(np.mean(clip_mse)),
                "pha_grad": float(np.mean(clip_grad)),
                "pha_dtssd": float(np.mean(dtssd_valid)),
            })

    if not results:
        raise FileNotFoundError(f"No predictions found in {pred_dir}")

    # Summary calculations
    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset", "clip", "pha_mad", "pha_mse", "pha_grad", "pha_dtssd"]
        )
        writer.writeheader()
        for r in results:
            writer.writerow(r)

        # Write dataset summaries
        for ds in datasets:
            ds_rows = [r for r in results if r["dataset"] == ds]
            if ds_rows:
                writer.writerow({
                    "dataset": ds,
                    "clip": "AVERAGE",
                    "pha_mad": float(np.mean([r["pha_mad"] for r in ds_rows])),
                    "pha_mse": float(np.mean([r["pha_mse"] for r in ds_rows])),
                    "pha_grad": float(np.mean([r["pha_grad"] for r in ds_rows])),
                    "pha_dtssd": float(np.mean([r["pha_dtssd"] for r in ds_rows])),
                })

        # Overall summary
        writer.writerow({
            "dataset": "ALL",
            "clip": "OVERALL_AVERAGE",
            "pha_mad": float(np.mean([r["pha_mad"] for r in results])),
            "pha_mse": float(np.mean([r["pha_mse"] for r in results])),
            "pha_grad": float(np.mean([r["pha_grad"] for r in results])),
            "pha_dtssd": float(np.mean([r["pha_dtssd"] for r in results])),
        })

    print(f"\n[OK] Saved raw metrics to {metrics_csv}")

    # Print summary table to console
    print("\n" + "=" * 80)
    print(f"{'Split':<22} | {'MAD (x1e3)':<12} | {'MSE (x1e3)':<12} | {'Grad':<10} | {'dtSSD (x1e2)':<12}")
    print("-" * 80)
    for ds in datasets:
        ds_rows = [r for r in results if r["dataset"] == ds]
        if ds_rows:
            avg_mad = np.mean([r["pha_mad"] for r in ds_rows])
            avg_mse = np.mean([r["pha_mse"] for r in ds_rows])
            avg_grad = np.mean([r["pha_grad"] for r in ds_rows])
            avg_dtssd = np.mean([r["pha_dtssd"] for r in ds_rows])
            print(f"{ds:<22} | {avg_mad:<12.3f} | {avg_mse:<12.3f} | {avg_grad:<10.3f} | {avg_dtssd:<12.3f}")

    all_mad = np.mean([r["pha_mad"] for r in results])
    all_mse = np.mean([r["pha_mse"] for r in results])
    all_grad = np.mean([r["pha_grad"] for r in results])
    all_dtssd = np.mean([r["pha_dtssd"] for r in results])
    print("-" * 80)
    print(f"{'Overall VideoMatte':<22} | {all_mad:<12.3f} | {all_mse:<12.3f} | {all_grad:<10.3f} | {all_dtssd:<12.3f}")
    print("=" * 80 + "\n")

    return results


def main():
    args = parse_args()

    eval_dir = Path(args.eval_dir)
    pred_dir = Path(args.pred_dir)
    checkpoint_path = Path(args.checkpoint)
    metrics_csv = Path(args.metrics_csv)

    if not eval_dir.is_dir():
        raise FileNotFoundError(f"Evaluation directory not found: {eval_dir}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA device required for evaluation.")

    print("=" * 70)
    print("RVM MOBILENETV3 OFFICIAL VIDEOMATTE 1080p BENCHMARK EVALUATION")
    print("=" * 70)
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Eval Data: {eval_dir}")
    print(f"Pred Output: {pred_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print("=" * 70)

    # 1. Prediction Generation
    if not args.skip_inference:
        print("\nLoading MattingNetwork (variant='mobilenetv3')...")
        model = load_model(checkpoint_path, device)
        print("[OK] Weights loaded successfully.")

        generate_predictions(model, eval_dir, pred_dir, args.downsample_ratio, device)
        # Free model memory before evaluation
        del model
        torch.cuda.empty_cache()

    # 2. Metric Evaluation
    evaluate_predictions(eval_dir, pred_dir, metrics_csv, device)


if __name__ == "__main__":
    main()
