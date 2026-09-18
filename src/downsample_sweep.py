"""
RVM MobileNetV3 Downsample Ratio Sensitivity Sweep.

Investigates edge blurring and boundary halo artifacts in 720p content by evaluating
RVM MobileNetV3 across four distinct internal feature resolutions:
    0.25 (180p feature map)
    0.375 (270p feature map)
    0.50 (360p feature map)
    0.60 (432p feature map)

Runs four completely independent inference passes with persistent recurrent states,
extracts post-warmup sample frames (frame >= 40), composites over a solid white background,
saves a 5-panel side-by-side comparison strip to results/downsample_sweep.png, and reports
offline inference throughput and compute-cost tradeoffs.

Strict Constraints:
- Offline file processing only (strictly NO cv2.VideoCapture(0) or live devices).
- No GUI display windows (strictly NO cv2.imshow).
- Model-loading and frame-conversion logic imported directly from src.test_inference.
- Throughput strictly labeled as offline file throughput.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

# Ensure repository root and RobustVideoMatting are accessible
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
RVM_REPO_DIR = PROJECT_ROOT / "RobustVideoMatting"
if str(RVM_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(RVM_REPO_DIR))

# Reuse validated model loading and tensor conversion functions directly
from src.test_inference import load_model, frame_to_tensor  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Downsample ratio sensitivity sweep for RVM MobileNetV3."
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to 720p input video file. If omitted, defaults to assets/video.mp4.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "results" / "downsample_sweep.png"),
        help="Path to save the 5-panel side-by-side comparison strip PNG.",
    )
    parser.add_argument(
        "--sample-frame",
        type=int,
        default=60,
        help="Post-warmup frame index to sample for comparison strip (default: 60).",
    )
    parser.add_argument(
        "--ratios",
        type=float,
        nargs="+",
        default=[0.25, 0.375, 0.5, 0.6],
        help="List of downsample ratios to evaluate (default: 0.25 0.375 0.5 0.6).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "models" / "rvm_mobilenetv3.pth"),
        help="Path to RVM checkpoint.",
    )
    return parser.parse_args()


def create_labeled_panel(image_bgr: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    """Draws a clean top banner with title and subtitle badges on the panel."""
    panel = image_bgr.copy()
    h, w = panel.shape[:2]
    banner_height = 56

    # Draw translucent dark banner
    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_height), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.80, panel, 0.20, 0, panel)

    # Outer border outline
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (50, 50, 50), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    # Main title
    cv2.putText(panel, title, (16, 24), font, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
    # Subtitle with metadata
    cv2.putText(panel, subtitle, (16, 46), font, 0.48, (180, 200, 220), 1, cv2.LINE_AA)
    return panel


def run_ratio_inference(
    model: torch.nn.Module,
    video_path: Path,
    ratio: float,
    sample_frame_idx: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Executes a fully independent inference pass over the video for a specific downsample_ratio.
    Returns:
        sample_input_bgr: The captured input frame at sample_frame_idx
        sample_composite_bgr: The composited frame over solid white at sample_frame_idx
        metrics: Dictionary of timing and throughput measurements
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Failed to open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Clamp sample frame index to valid range
    target_idx = min(sample_frame_idx, total_frames - 1)

    # Fresh recurrent state initialized to None (never shared or recycled across ratios)
    rec = [None] * 4

    # Diagnostic solid white background: [1.0, 1.0, 1.0]
    white_bg = torch.tensor([1.0, 1.0, 1.0], device=device).view(1, 3, 1, 1)

    sample_input_bgr = None
    sample_composite_bgr = None

    t_decode_total = 0.0
    t_prep_total = 0.0
    t_gpu_infer_total = 0.0
    pass_start_time = time.perf_counter()

    frame_idx = 0
    with torch.inference_mode():
        while True:
            # Stage A: Decode
            t0 = time.perf_counter()
            ret, frame_bgr = cap.read()
            t1 = time.perf_counter()
            t_decode_total += (t1 - t0)

            if not ret:
                break

            # Capture input frame at target index
            if frame_idx == target_idx or sample_input_bgr is None:
                sample_input_bgr = frame_bgr.copy()

            # Stage B: Preprocessing
            t2 = time.perf_counter()
            src = frame_to_tensor(frame_bgr, device)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            t_prep_total += (t3 - t2)

            # Stage C: Pure GPU Forward Pass
            t4 = time.perf_counter()
            fgr, pha, *rec = model(src, *rec, downsample_ratio=ratio)
            torch.cuda.synchronize()
            t5 = time.perf_counter()
            t_gpu_infer_total += (t5 - t4)

            # If current frame is the target sample frame, composite over solid white
            if frame_idx == target_idx:
                com = fgr * pha + white_bg * (1.0 - pha)
                com = com.clamp(0.0, 1.0)
                com_hwc = (com[0].permute(1, 2, 0) * 255.0).byte().cpu().numpy()
                sample_composite_bgr = cv2.cvtColor(com_hwc, cv2.COLOR_RGB2BGR)

            frame_idx += 1

    cap.release()
    pass_end_time = time.perf_counter()
    total_pass_time = pass_end_time - pass_start_time
    actual_frames = frame_idx

    # Fallback guard
    if sample_composite_bgr is None:
        com = fgr * pha + white_bg * (1.0 - pha)
        com = com.clamp(0.0, 1.0)
        com_hwc = (com[0].permute(1, 2, 0) * 255.0).byte().cpu().numpy()
        sample_composite_bgr = cv2.cvtColor(com_hwc, cv2.COLOR_RGB2BGR)

    pure_gpu_fps = actual_frames / t_gpu_infer_total if t_gpu_infer_total > 0 else 0
    stage_fps = actual_frames / (t_decode_total + t_prep_total + t_gpu_infer_total) if (t_decode_total + t_prep_total + t_gpu_infer_total) > 0 else 0
    total_pass_fps = actual_frames / total_pass_time if total_pass_time > 0 else 0

    metrics = {
        "actual_frames": actual_frames,
        "width": width,
        "height": height,
        "nominal_fps": fps,
        "t_decode": t_decode_total,
        "t_prep": t_prep_total,
        "t_gpu_infer": t_gpu_infer_total,
        "t_total_pass": total_pass_time,
        "pure_gpu_fps": pure_gpu_fps,
        "stage_fps": stage_fps,
        "total_pass_fps": total_pass_fps,
    }
    return sample_input_bgr, sample_composite_bgr, metrics


def main():
    args = parse_args()

    # 1. Hardware Check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA device required but not available. Please verify GPU setup.")

    # 2. Resolve Input Video File
    if args.video:
        video_path = Path(args.video)
        if not video_path.is_file():
            # Check for common name transpositions (e.g. walking_man vs man_walking)
            alt_name = video_path.name.replace("walking_man", "man_walking")
            if alt_name != video_path.name and (video_path.parent / alt_name).is_file():
                video_path = video_path.parent / alt_name
            else:
                # Also check in PROJECT_ROOT / assets
                assets_alt = PROJECT_ROOT / "assets" / alt_name
                if assets_alt.is_file():
                    video_path = assets_alt
    else:
        # Default to assets/video.mp4 (woman with fine hair and waving motion)
        video_path = PROJECT_ROOT / "assets" / "video.mp4"
        if not video_path.is_file():
            candidates = [f for f in (PROJECT_ROOT / "assets").glob("*.mp4") if f.is_file()]
            if not candidates:
                print("\n" + "!" * 75)
                print("ERROR: No test video found in assets/!")
                print("Please place a test video in assets/ or specify --video <path>.")
                print("!" * 75 + "\n")
                sys.exit(1)
            video_path = candidates[0]

    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    # Inspect video dimensions dynamically
    cap_meta = cv2.VideoCapture(str(video_path))
    v_width = int(cap_meta.get(cv2.CAP_PROP_FRAME_WIDTH))
    v_height = int(cap_meta.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_meta.release()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    ratios = sorted(args.ratios)

    print("=" * 82)
    print("RVM DOWNSAMPLE RATIO SENSITIVITY SWEEP (OFFLINE BENCHMARK)")
    print("=" * 82)
    print(f"Device:               {torch.cuda.get_device_name(0)} ({device})")
    print(f"Input Video:          {video_path} ({v_width}x{v_height})")
    print(f"Target Sample Frame:  Frame {args.sample_frame} (post recurrent warm-up)")
    print(f"Evaluation Ratios:    {ratios}")
    print(f"Output Comparison:    {output_path}")
    print("=" * 82)

    # 3. Model Loading (Reusing validated function)
    print("\nLoading RVM MobileNetV3 Checkpoint...")
    model = load_model(checkpoint_path, device, variant="mobilenetv3")
    print("[OK] Model loaded into CUDA memory.\n")

    # 4. Run Independent Sweeps
    sweep_results = []
    panels = []
    base_input_bgr = None

    for idx, ratio in enumerate(ratios, 1):
        feature_h = int(round(v_height * ratio))
        feature_w = int(round(v_width * ratio))
        print(f"[{idx}/{len(ratios)}] Executing pass: downsample_ratio = {ratio:.3f} (internal: {feature_w}x{feature_h})...")

        input_bgr, comp_bgr, metrics = run_ratio_inference(
            model=model,
            video_path=video_path,
            ratio=ratio,
            sample_frame_idx=args.sample_frame,
            device=device,
        )

        if base_input_bgr is None:
            base_input_bgr = input_bgr

        sweep_results.append({
            "ratio": ratio,
            "feature_res": f"{feature_w}x{feature_h}",
            "internal_h": feature_h,
            "metrics": metrics,
            "composite": comp_bgr,
        })
        print(
            f"  -> Done in {metrics['t_total_pass']:.2f}s | "
            f"GPU Forward: {metrics['t_gpu_infer']:.2f}s ({metrics['pure_gpu_fps']:.1f} fps) | "
            f"Stage: {metrics['stage_fps']:.1f} offline frames/sec"
        )

    # 5. Build 5-Panel Comparison Strip
    print(f"\nConstructing 5-panel side-by-side comparison strip (Frame {args.sample_frame})...")
    # Panel 1: Original input frame
    h, w = base_input_bgr.shape[:2]
    input_panel = create_labeled_panel(
        base_input_bgr,
        "Input Video Frame",
        f"Frame {args.sample_frame} | Resolution: {w}x{h}",
    )
    panels.append(input_panel)

    # Panels 2-5: Composites over solid white for each ratio
    for res in sweep_results:
        r = res["ratio"]
        fh = res["internal_h"]
        fps_val = res["metrics"]["pure_gpu_fps"]
        panel = create_labeled_panel(
            res["composite"],
            f"Ratio {r:.3f}",
            f"Feature: {fh}p | GPU: {fps_val:.1f} fps",
        )
        panels.append(panel)

    strip_bgr = np.hstack(panels)
    cv2.imwrite(str(output_path), strip_bgr)
    strip_size_kb = output_path.stat().st_size / 1024.0
    print(f"[OK] Saved comparison strip: {output_path} ({strip_bgr.shape[1]}x{strip_bgr.shape[0]}px, {strip_size_kb:.1f} KB)")

    # 6. Print Tradeoff & Benchmark Table
    baseline_gpu_time = sweep_results[0]["metrics"]["t_gpu_infer"]
    baseline_fps = sweep_results[0]["metrics"]["pure_gpu_fps"]

    print("\n" + "=" * 85)
    print("DOWNSAMPLE RATIO SENSITIVITY: SPEED VS. QUALITY TRADEOFF REPORT")
    print("=" * 85)
    print(f"Input Video: {video_path.name} ({w}x{h}, {sweep_results[0]['metrics']['actual_frames']} frames)")
    print(f"Sample Frame: Frame {args.sample_frame} (solid white diagnostic composite)")
    print("-" * 85)
    header = f"{'Ratio':<8} | {'Internal Res':<14} | {'GPU Time (s)':<13} | {'GPU Speed':<15} | {'Stage FPS':<12} | {'Compute Cost':<12}"
    print(header)
    print("-" * 85)

    for res in sweep_results:
        r = res["ratio"]
        feat = res["feature_res"]
        gpu_t = res["metrics"]["t_gpu_infer"]
        gpu_fps = res["metrics"]["pure_gpu_fps"]
        stage_fps = res["metrics"]["stage_fps"]
        cost_overhead = ((gpu_t / baseline_gpu_time) - 1.0) * 100.0 if baseline_gpu_time > 0 else 0.0
        cost_str = f"+{cost_overhead:5.1f}%" if cost_overhead > 0 else "Baseline"

        row = (
            f"{r:<8.3f} | {feat:<14} | {gpu_t:13.3f} | "
            f"{gpu_fps:11.1f} fps | {stage_fps:8.1f} fps | {cost_str:<12}"
        )
        print(row)

    print("-" * 85)
    print(
        "[NOTE] All throughput metrics denote offline file-to-file processing speed\n"
        "(cv2.VideoCapture disk decode -> GPU tensor conversion -> RVM inference),\n"
        "NOT live camera-to-screen performance."
    )
    print("=" * 85 + "\n")


if __name__ == "__main__":
    main()
