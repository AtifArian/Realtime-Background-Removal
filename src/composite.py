"""
Offline Virtual Scene Compositing Pipeline using RVM MobileNetV3 and OpenCV.

Takes an input video file, executes a single-pass RVM inference to extract foreground (fgr)
and alpha matte (pha) with persistent recurrent states, and composites the video against
multiple replacement backgrounds (static images or looping videos).

Outputs:
- <output-dir>/composite_<background_stem>.mp4 for each background.
- <output-dir>/comparison_frame_<idx>.png side-by-side comparison strips for sample frames.
- Granular timing and offline throughput summary (strictly labeled as offline file throughput).

Strict Constraints:
- Offline file processing only (strictly NO cv2.VideoCapture(0) or live devices).
- No GUI display windows (strictly NO cv2.imshow).
- Model-loading and frame-conversion logic imported directly from src.test_inference.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple, Union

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

# Import validated model loading and tensor conversion functions directly
from src.test_inference import load_model, frame_to_tensor  # noqa: E402


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Composite video against virtual backgrounds using RVM MobileNetV3."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the offline input video file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save composited videos and comparison strips.",
    )
    parser.add_argument(
        "--backgrounds",
        type=str,
        nargs="*",
        default=None,
        help="Paths to replacement background images or videos. If omitted, uses assets/backgrounds/.",
    )
    parser.add_argument(
        "--downsample-ratio",
        type=float,
        default=0.25,
        help="Downsample ratio for RVM inference (default: 0.25).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "models" / "rvm_mobilenetv3.pth"),
        help="Path to RVM checkpoint.",
    )
    return parser.parse_args()


def discover_backgrounds(assets_bg_dir: Path) -> List[Path]:
    """Discover all valid background images and videos in assets/backgrounds/."""
    valid_exts = SUPPORTED_IMAGE_EXTS | SUPPORTED_VIDEO_EXTS
    if not assets_bg_dir.is_dir():
        return []
    bg_files = [
        f for f in sorted(assets_bg_dir.iterdir())
        if f.is_file() and f.suffix.lower() in valid_exts
    ]
    return bg_files


def resize_cover_crop(image_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """
    Scale image to cover target (width, height) while preserving aspect ratio,
    then center-crop to exact dimensions.
    """
    img_h, img_w = image_bgr.shape[:2]
    if img_w == target_w and img_h == target_h:
        return image_bgr

    scale = max(target_w / img_w, target_h / img_h)
    new_w = int(round(img_w * scale))
    new_h = int(round(img_h * scale))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=interp)

    # Center crop
    start_x = max(0, (new_w - target_w) // 2)
    start_y = max(0, (new_h - target_h) // 2)
    cropped = resized[start_y : start_y + target_h, start_x : start_x + target_w]

    # Guard against 1-pixel rounding discrepancies
    if cropped.shape[1] != target_w or cropped.shape[0] != target_h:
        cropped = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return cropped


class BackgroundProvider:
    """
    Manages background frames for either still image or video backgrounds.
    Handles aspect-ratio preserving cover cropping and video looping.
    """
    def __init__(self, bg_path: Path, target_w: int, target_h: int, device: torch.device):
        self.bg_path = bg_path
        self.target_w = target_w
        self.target_h = target_h
        self.device = device
        self.stem = bg_path.stem
        self.ext = bg_path.suffix.lower()
        self.is_video = self.ext in SUPPORTED_VIDEO_EXTS
        self.is_image = self.ext in SUPPORTED_IMAGE_EXTS

        if not (self.is_video or self.is_image):
            raise ValueError(f"Unsupported background format: {bg_path}")

        if self.is_image:
            img = cv2.imread(str(bg_path), cv2.IMREAD_COLOR)
            if img is None:
                raise IOError(f"Failed to read background image: {bg_path}")
            cropped_bgr = resize_cover_crop(img, target_w, target_h)
            cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
            # Float tensor [1, 3, H, W] in [0.0, 1.0]
            self.static_tensor = (
                torch.from_numpy(cropped_rgb)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
                .div(255.0)
                .to(device)
            )
            self.cap = None
        else:
            self.static_tensor = None
            self.cap = cv2.VideoCapture(str(bg_path))
            if not self.cap.isOpened():
                raise IOError(f"Failed to open background video: {bg_path}")
            self.video_total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def get_frame_tensor(self, frame_idx: int) -> torch.Tensor:
        """Returns background frame as float tensor [1, 3, H, W] on device."""
        if self.static_tensor is not None:
            return self.static_tensor

        # Video background: read next frame, loop if exhausted
        ret, frame_bgr = self.cap.read()
        if not ret:
            # Rewind to frame 0 and read
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame_bgr = self.cap.read()
            if not ret:
                raise IOError(f"Failed to read looped frame from background video: {self.bg_path}")

        cropped_bgr = resize_cover_crop(frame_bgr, self.target_w, self.target_h)
        cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
        return (
            torch.from_numpy(cropped_rgb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div(255.0)
            .to(self.device)
        )

    def close(self):
        if self.cap is not None:
            self.cap.release()


def verify_output_video(video_path: Path, expected_frames: int, expected_w: int, expected_h: int):
    """
    Verifies that the generated video file exists, is non-empty,
    and can be reopened and decoded by cv2.VideoCapture.
    """
    if not video_path.is_file():
        raise FileNotFoundError(f"Output video was not created: {video_path}")

    file_size = video_path.stat().st_size
    if file_size < 10000:  # Less than 10 KB is suspiciously small/corrupt
        raise ValueError(f"Output video {video_path.name} is unexpectedly small: {file_size} bytes.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Generated video {video_path.name} could not be opened by VideoCapture.")

    actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ret, first_frame = cap.read()
    cap.release()

    if not ret or first_frame is None:
        raise ValueError(f"Generated video {video_path.name} failed first-frame decode check.")

    frame_h, frame_w = first_frame.shape[:2]
    if (frame_w, frame_h) != (expected_w, expected_h):
        raise ValueError(
            f"Generated video resolution mismatch: expected {expected_w}x{expected_h}, got {frame_w}x{frame_h}."
        )

    return file_size, actual_frames


def create_labeled_panel(image_bgr: np.ndarray, label: str) -> np.ndarray:
    """Draws a neat dark banner with clean white text on top of the image."""
    panel = image_bgr.copy()
    h, w = panel.shape[:2]
    banner_height = 40
    # Draw translucent top banner
    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, panel, 0.25, 0, panel)

    # Draw border outline
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (60, 60, 60), 2)

    # Draw text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
    text_x = 15
    text_y = int((banner_height + text_size[1]) / 2) - 2
    cv2.putText(panel, label, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return panel


def main():
    args = parse_args()
    total_pipeline_start = time.perf_counter()

    # 1. Hardware & Environment Check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA device required but not available. Please verify GPU setup.")

    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video file not found: {input_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Resolve Backgrounds
    assets_bg_dir = PROJECT_ROOT / "assets" / "backgrounds"
    if args.backgrounds:
        bg_paths = [Path(p) for p in args.backgrounds]
        for p in bg_paths:
            if not p.is_file():
                raise FileNotFoundError(f"Specified background file not found: {p}")
    else:
        bg_paths = discover_backgrounds(assets_bg_dir)
        if not bg_paths:
            print("\n" + "!" * 75)
            print("FATAL ERROR: No background files found!")
            print(f"Directory '{assets_bg_dir}' is empty and no --backgrounds were provided.")
            print("Per research constraints, automatic fallback placeholders are strictly prohibited.")
            print("Please populate assets/backgrounds/ with replacement images/videos.")
            print("!" * 75 + "\n")
            sys.exit(1)

    print("=" * 75)
    print("RVM OFFLINE VIRTUAL SCENE COMPOSITING PIPELINE")
    print("=" * 75)
    print(f"Device: {torch.cuda.get_device_name(0)} ({device})")
    print(f"Input Video: {input_path}")
    print(f"Output Directory: {out_dir}")
    print(f"Downsample Ratio: {args.downsample_ratio}")
    print(f"Model Checkpoint: {args.checkpoint}")
    print(f"Active Backgrounds ({len(bg_paths)}):")
    for bg in bg_paths:
        print(f"  - {bg.name} ({'video' if bg.suffix.lower() in SUPPORTED_VIDEO_EXTS else 'image'})")
    print("=" * 75)

    # 3. Model Loading (Reusing validated function from src/test_inference.py)
    print("\n[Phase 1/4] Loading RVM MobileNetV3 Checkpoint...")
    model = load_model(args.checkpoint, device, variant="mobilenetv3")
    print("[OK] Model loaded and ready.")

    # 4. Open Input Video
    print(f"\n[Phase 2/4] Opening input video: '{input_path.name}'...")
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise IOError(f"Failed to open input video: {input_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[OK] Video parameters: {width}x{height}, {fps:.2f} fps, {total_frames} total frames.")

    if total_frames <= 0:
        raise ValueError("Input video reports 0 frames.")

    sample_indices = sorted(list({0, total_frames // 2, total_frames - 1}))
    print(f"[OK] Comparison strip target frame indices: {sample_indices}")

    # 5. SINGLE-PASS INFERENCE
    # Run the model exactly ONCE per input video. Store (fgr, pha) predictions in memory.
    print("\n[Phase 3/4] Executing SINGLE-PASS Recurrent RVM Inference...")
    print("Enforcing: persistent recurrent states (never reset mid-clip), cached (fgr, pha).\n")

    t_decode_total = 0.0
    t_prep_total = 0.0
    t_infer_total = 0.0

    rec = [None] * 4
    cached_fgr = []
    cached_pha = []
    cached_sample_inputs = {}  # {frame_idx: input_bgr} for comparison strips

    frame_idx = 0
    with torch.inference_mode():
        while True:
            # Stage A: Decode frame
            t0 = time.perf_counter()
            ret, frame_bgr = cap.read()
            t1 = time.perf_counter()
            t_decode_total += (t1 - t0)

            if not ret:
                break

            if frame_idx in sample_indices:
                cached_sample_inputs[frame_idx] = frame_bgr.copy()

            # Stage B: Preprocessing (Reusing validated frame_to_tensor from src/test_inference.py)
            t2 = time.perf_counter()
            src = frame_to_tensor(frame_bgr, device)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            t_prep_total += (t3 - t2)

            # Stage C: Model Inference
            t4 = time.perf_counter()
            fgr, pha, *rec = model(src, *rec, downsample_ratio=args.downsample_ratio)
            torch.cuda.synchronize()
            t5 = time.perf_counter()
            t_infer_total += (t5 - t4)

            # Cache predictions in CPU memory to avoid VRAM bloat for longer videos
            cached_fgr.append(fgr.squeeze(0).cpu())
            cached_pha.append(pha.squeeze(0).cpu())

            frame_idx += 1
            if frame_idx % 40 == 0 or frame_idx == total_frames:
                print(f"  -> Inferred frames {frame_idx}/{total_frames} (pha min/max: {pha.min().item():.2f}/{pha.max().item():.2f})")

    cap.release()
    actual_frames = frame_idx
    print(f"[OK] Single-pass inference complete. Cached {actual_frames} frame predictions.")

    # 6. MULTI-BACKGROUND COMPOSITING PASS
    print(f"\n[Phase 4/4] Compositing against {len(bg_paths)} replacement backgrounds...")
    print("Performing per-pixel blending: out = fgr * pha + bg * (1 - pha)")
    print("Encoding output MP4 videos using explicit fourcc 'mp4v'...\n")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    bg_timing_records = []
    # Dict to collect composited sample frames: {sample_idx: {bg_stem: composite_bgr}}
    sample_composites = {idx: {} for idx in sample_indices}

    for bg_idx, bg_path in enumerate(bg_paths, 1):
        bg_stem = bg_path.stem
        out_video_path = out_dir / f"composite_{bg_stem}.mp4"
        print(f"[{bg_idx}/{len(bg_paths)}] Processing background: '{bg_stem}' ({bg_path.suffix})...")

        provider = BackgroundProvider(bg_path, width, height, device)
        writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise IOError(f"Failed to open VideoWriter for '{out_video_path}'")

        t_comp_bg = 0.0
        t_encode_bg = 0.0

        for f_idx in range(actual_frames):
            # Load fgr and pha onto GPU for vectorized blend arithmetic
            fgr_t = cached_fgr[f_idx].unsqueeze(0).to(device)
            pha_t = cached_pha[f_idx].unsqueeze(0).to(device)

            # Stage D: Compositing
            tc0 = time.perf_counter()
            bg_t = provider.get_frame_tensor(f_idx)
            # Per-pixel compositing formula: com = fgr * pha + bg * (1 - pha)
            com = fgr_t * pha_t + bg_t * (1.0 - pha_t)
            com = com.clamp(0.0, 1.0)
            # Convert to uint8 BGR
            com_hwc = (com[0].permute(1, 2, 0) * 255.0).byte().cpu().numpy()
            com_bgr = cv2.cvtColor(com_hwc, cv2.COLOR_RGB2BGR)
            torch.cuda.synchronize()
            tc1 = time.perf_counter()
            t_comp_bg += (tc1 - tc0)

            # Stage E: Encode to video
            te0 = time.perf_counter()
            writer.write(com_bgr)
            te1 = time.perf_counter()
            t_encode_bg += (te1 - te0)

            # Cache sample frame for comparison strip
            if f_idx in sample_indices:
                sample_composites[f_idx][bg_stem] = com_bgr.copy()

        writer.release()
        provider.close()

        # Robust integrity verification of written MP4
        size_bytes, verify_frames = verify_output_video(out_video_path, actual_frames, width, height)
        size_kb = size_bytes / 1024.0

        bg_total_time = t_comp_bg + t_encode_bg
        bg_fps = actual_frames / bg_total_time if bg_total_time > 0 else 0
        bg_timing_records.append({
            "stem": bg_stem,
            "comp_time": t_comp_bg,
            "encode_time": t_encode_bg,
            "total_time": bg_total_time,
            "fps": bg_fps,
            "size_kb": size_kb,
            "path": out_video_path,
        })
        print(
            f"  [OK] Saved {out_video_path.name} | Size: {size_kb:.1f} KB | "
            f"Frames: {verify_frames} | Offline Blend+Encode: {bg_fps:.1f} fps"
        )

    # 7. GENERATE COMPARISON STRIPS
    print("\nGenerating side-by-side comparison strips for sample frames...")
    strip_paths = []
    for s_idx in sample_indices:
        panels = []
        # Panel 1: Original input frame
        input_panel = create_labeled_panel(cached_sample_inputs[s_idx], "Input Video")
        panels.append(input_panel)

        # Subsequent panels: Composites against each background
        for bg in bg_paths:
            bg_name = bg.stem.replace("_", " ").title()
            comp_bgr = sample_composites[s_idx][bg.stem]
            comp_panel = create_labeled_panel(comp_bgr, f"BG: {bg_name}")
            panels.append(comp_panel)

        # Horizontally concatenate all panels
        strip_bgr = np.hstack(panels)
        strip_filename = f"comparison_frame_{s_idx:03d}.png"
        strip_path = out_dir / strip_filename
        cv2.imwrite(str(strip_path), strip_bgr)
        strip_paths.append(strip_path)
        print(f"  [OK] Saved comparison strip: {strip_path.name} (width: {strip_bgr.shape[1]}px, height: {strip_bgr.shape[0]}px)")

    total_pipeline_end = time.perf_counter()
    total_wall_time = total_pipeline_end - total_pipeline_start

    # 8. TIMING & OFFLINE THROUGHPUT SUMMARY REPORT
    infer_total_time = t_decode_total + t_prep_total + t_infer_total
    infer_stage_fps = actual_frames / infer_total_time if infer_total_time > 0 else 0
    pure_infer_fps = actual_frames / t_infer_total if t_infer_total > 0 else 0
    overall_pipeline_fps = (actual_frames * len(bg_paths)) / total_wall_time if total_wall_time > 0 else 0

    print("\n" + "=" * 75)
    print("OFFLINE FILE THROUGHPUT & TIMING BREAKDOWN")
    print("=" * 75)
    print(f"Input Video:        {input_path.name} ({width}x{height}, {actual_frames} frames @ {fps:.2f} nominal fps)")
    print(f"Total Wall Time:    {total_wall_time:.2f} s")
    print(f"Number of BGs:      {len(bg_paths)}")
    print("-" * 75)
    print("STAGE 1: SINGLE-PASS INFERENCE (Executed exactly ONCE)")
    print(f"  - Frame Read/Decode:      {t_decode_total:6.3f} s  ({actual_frames / t_decode_total:6.1f} frames/sec)")
    print(f"  - Tensor Preprocess:      {t_prep_total:6.3f} s  ({actual_frames / t_prep_total:6.1f} frames/sec)")
    print(f"  - Model Inference (GPU):  {t_infer_total:6.3f} s  ({pure_infer_fps:6.1f} frames/sec)")
    print(f"  -> Total Single-Pass:     {infer_total_time:6.3f} s  ({infer_stage_fps:6.1f} offline frames/sec)")
    print("-" * 75)
    print("STAGE 2: PER-BACKGROUND COMPOSITING & ENCODING")
    for rec_bg in bg_timing_records:
        print(
            f"  - {rec_bg['stem']:<15} | Blend: {rec_bg['comp_time']:5.2f} s | "
            f"Encode: {rec_bg['encode_time']:5.2f} s | Total: {rec_bg['total_time']:5.2f} s | "
            f"{rec_bg['fps']:5.1f} offline frames/sec | {rec_bg['size_kb']:6.1f} KB"
        )
    print("-" * 75)
    print(f"Total Video Frames Generated: {actual_frames * len(bg_paths)} frames across {len(bg_paths)} videos")
    print(f"Overall End-to-End Throughput: {overall_pipeline_fps:.1f} composited frames/sec")
    print("=" * 75)
    print(
        "[NOTE] All throughput metrics denote offline file-to-file processing speed\n"
        "(cv2.VideoCapture disk decode -> GPU tensor -> RVM inference -> compositing -> cv2.VideoWriter disk encode),\n"
        "NOT live camera-to-screen performance."
    )
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
