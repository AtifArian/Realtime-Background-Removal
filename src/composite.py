"""
Offline Virtual Scene Compositing Pipeline using RVM MobileNetV3 and OpenCV.

Takes an input video file, runs one RVM inference pass to extract foreground (fgr) and
alpha matte (pha) with persistent recurrent states, and composites each frame against every
replacement background (static images or looping videos) as it is decoded. Memory use does
not grow with video length. Audio is not copied to the output.

Outputs:
- <output-dir>/composite_<background_stem>.mp4 for each background.
- <output-dir>/comparison_frame_<idx>.png side-by-side comparison strips for sample frames.
- Per-stage timing summary (offline file throughput, not live camera speed).

Strict Constraints:
- Offline file processing only (strictly NO cv2.VideoCapture(0) or live devices).
- No GUI display windows (strictly NO cv2.imshow).
- Model-loading and frame-conversion logic imported directly from src.rvm.
"""

import argparse
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import List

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
from src.rvm import load_model, frame_to_tensor  # noqa: E402


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Composite video against virtual backgrounds using RVM MobileNetV3."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to the offline input video file. If omitted, uses the latest video placed in assets/.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save composited videos. If omitted, defaults to results/composite_<video_name>/.",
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
        default=0.50,
        help="Downsample ratio for RVM inference (default: 0.50, chosen on 720p footage; for 1080p RVM suggests 0.25 for portraits, 0.4 for full body).",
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


def check_unique_stems(bg_paths: List[Path]) -> None:
    """Each background is written to composite_<stem>.mp4, so stems must not repeat."""
    repeated = [stem for stem, n in Counter(p.stem for p in bg_paths).items() if n > 1]
    if repeated:
        raise ValueError(f"Backgrounds share a name and would overwrite each other: {', '.join(repeated)}")


def count_frames(video_path: Path) -> int:
    """Count decodable frames. Container headers are often wrong, so the stream is walked."""
    cap = cv2.VideoCapture(str(video_path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def find_uploaded_videos(assets_dir: Path) -> List[Path]:
    """Discover all uploaded candidate video files in assets/ sorted by modification time."""
    if not assets_dir.is_dir():
        return []
    videos = [
        f for f in sorted(assets_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        if f.is_file() and f.suffix.lower() in SUPPORTED_VIDEO_EXTS
    ]
    return videos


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
    Verifies that the generated video exists, can be reopened and decoded,
    and has the expected resolution and frame count.
    """
    if not video_path.is_file():
        raise FileNotFoundError(f"Output video was not created: {video_path}")

    file_size = video_path.stat().st_size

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

    if actual_frames != expected_frames:
        raise ValueError(f"Generated video {video_path.name} has {actual_frames} frames, expected {expected_frames}.")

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


class StageTimer:
    """Accumulates wall time per named stage, waiting for the GPU at the end of each."""
    def __init__(self):
        self.start = time.perf_counter()
        self.stages = {}

    @contextmanager
    def __call__(self, name: str):
        t0 = time.perf_counter()
        yield
        torch.cuda.synchronize()
        self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - t0

    def report(self, frames: int, videos: int) -> None:
        total = time.perf_counter() - self.start
        rows = {**self.stages, "Other (Python overhead)": total - sum(self.stages.values())}
        print("\nOFFLINE FILE THROUGHPUT (disk to disk, not live camera speed)")
        print("-" * 60)
        for name, seconds in rows.items():
            print(f"{name:<34} {seconds:8.3f} s  {seconds / total:6.1%}")
        print("-" * 60)
        print(f"{'Total':<34} {total:8.3f} s")
        print(f"{frames} input frames x {videos} backgrounds: "
              f"{frames / total:.1f} input frames/s, {frames * videos / total:.1f} composited frames/s")


def main():
    args = parse_args()
    timed = StageTimer()

    # 1. Hardware & Environment Check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA device required but not available. Please verify GPU setup.")

    # Resolve Input Video
    assets_dir = PROJECT_ROOT / "assets"
    if args.input:
        input_path = Path(args.input)
    else:
        uploaded = find_uploaded_videos(assets_dir)
        if not uploaded:
            print("\n" + "!" * 75)
            print("ERROR: No input video specified and none found in assets/!")
            print("Please place a video file (.mp4, .mov, .avi, .mkv) in assets/ or pass --input <path>.")
            print("!" * 75 + "\n")
            sys.exit(1)
        input_path = uploaded[0]
        print(f"[Auto-Detected Input Video] Using latest video in assets/: {input_path.name}")

    if not input_path.is_file():
        if (assets_dir / input_path).is_file():
            input_path = assets_dir / input_path
        else:
            raise FileNotFoundError(f"Input video file not found: {input_path}")

    # Resolve Output Directory
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = PROJECT_ROOT / "results" / f"composite_{input_path.stem}"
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

    check_unique_stems(bg_paths)

    print("\n[1/3] Loading model...")
    with timed("Model load"):
        model = load_model(args.checkpoint, device, variant="mobilenetv3")

    with timed("Frame count"):
        total_frames = count_frames(input_path)
    if total_frames == 0:
        raise ValueError(f"No frames could be decoded from input video: {input_path}")

    with timed("Setup"):
        cap = cv2.VideoCapture(str(input_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        outputs = []
        for bg_path in bg_paths:
            out_path = out_dir / f"composite_{bg_path.stem}.mp4"
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
            if not writer.isOpened():
                raise IOError(f"Failed to open VideoWriter for '{out_path}'")
            outputs.append((out_path, BackgroundProvider(bg_path, width, height, device), writer))

    print(f"\n[2/3] Compositing {total_frames} frames ({width}x{height}, {fps:.2f} fps) "
          f"onto {len(outputs)} backgrounds...")
    sample_indices = {0, total_frames // 2, total_frames - 1}
    samples = {}  # frame index -> [input frame, composite per background]
    rec = [None] * 4  # Recurrent state, carried across the whole clip
    frame_idx = 0
    with torch.inference_mode():
        while True:
            with timed("Decode"):
                ret, frame_bgr = cap.read()
            if not ret:
                break
            with timed("Preprocess and upload"):
                src = frame_to_tensor(frame_bgr, device)
            with timed("RVM forward pass"):
                fgr, pha, *rec = model(src, *rec, downsample_ratio=args.downsample_ratio)

            panels = [frame_bgr]
            for _, provider, writer in outputs:
                with timed("Background frames"):
                    bg = provider.get_frame_tensor(frame_idx)
                with timed("Blend"):
                    com = (fgr * pha + bg * (1.0 - pha)).clamp(0.0, 1.0)
                    com = (com[0].permute(1, 2, 0) * 255.0).byte()
                with timed("Download to host"):
                    com = com.cpu().numpy()
                with timed("Encode"):
                    com_bgr = cv2.cvtColor(com, cv2.COLOR_RGB2BGR)
                    writer.write(com_bgr)
                panels.append(com_bgr)

            if frame_idx in sample_indices:
                samples[frame_idx] = panels
            frame_idx += 1
            if frame_idx % 40 == 0 or frame_idx == total_frames:
                print(f"  {frame_idx}/{total_frames} frames")

    print("\n[3/3] Checking outputs and writing comparison strips...")
    with timed("Verify and comparison strips"):
        cap.release()
        for out_path, provider, writer in outputs:
            writer.release()
            provider.close()
            size_bytes, _ = verify_output_video(out_path, frame_idx, width, height)
            print(f"  {out_path} ({size_bytes / 1e6:.1f} MB)")

        labels = ["Input Video"] + [f"BG: {bg.stem.replace('_', ' ').title()}" for bg in bg_paths]
        for idx, panels in samples.items():
            strip_path = out_dir / f"comparison_frame_{idx:03d}.png"
            cv2.imwrite(str(strip_path), np.hstack([create_labeled_panel(p, t) for p, t in zip(panels, labels)]))
            print(f"  {strip_path}")

    timed.report(frame_idx, len(outputs))


if __name__ == "__main__":
    main()
