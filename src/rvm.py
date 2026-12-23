"""
Shared RVM helpers (load_model, frame_to_tensor) and a visual check.

Run directly, it processes a real video file offline, propagates recurrent states across all frames,
and saves visual verification frames (input, alpha matte, estimated foreground,
and solid-background composite) to results/sample_frames/ for inspection.

Strict Constraints:
- Offline file processing only (strictly NO cv2.VideoCapture(0) or live devices).
- No GUI display windows (strictly NO cv2.imshow).
- No FPS or latency measurements.
"""

import argparse
import sys
from pathlib import Path
import cv2
import torch

# Ensure reference repository is accessible for importing the MattingNetwork model
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RVM_REPO_DIR = PROJECT_ROOT / "RobustVideoMatting"
if str(RVM_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(RVM_REPO_DIR))


def find_test_video(assets_dir: Path) -> Path:
    """Find a candidate real video file in assets/ directory."""
    valid_extensions = {".mp4", ".mov", ".avi", ".mkv"}
    if assets_dir.is_dir():
        for item in sorted(assets_dir.iterdir()):
            if item.is_file() and item.suffix.lower() in valid_extensions:
                return item
    return None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Verify RVM MobileNetV3 inference correctness visually on a real offline video."
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to an offline video file. If omitted, searches assets/ for a real video.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "models" / "rvm_mobilenetv3.pth"),
        help="Path to rvm_mobilenetv3.pth checkpoint.",
    )
    parser.add_argument(
        "--downsample-ratio",
        type=float,
        default=0.25,
        help="Downsample ratio guideline (default: 0.25 for 1080p, 0.375 for 720p).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "results" / "sample_frames"),
        help="Directory to save visual verification frame images.",
    )
    return parser.parse_args()


def load_model(checkpoint_path, device: torch.device, variant: str = "mobilenetv3") -> torch.nn.Module:
    """Load RVM MattingNetwork from checkpoint onto specified device."""
    # Imported here so that --help and the tests work before RobustVideoMatting is cloned
    try:
        from model import MattingNetwork  # type: ignore
    except ModuleNotFoundError as e:
        if e.name != "model":
            raise
        raise ModuleNotFoundError(
            f"RobustVideoMatting not found at {RVM_REPO_DIR}. Clone it as described in README.md."
        ) from None

    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"Checkpoint file not found at {ckpt}. "
            "Please download rvm_mobilenetv3.pth into models/ before running."
        )
    model = MattingNetwork(variant=variant).eval().to(device)
    state_dict = torch.load(str(ckpt), map_location=device)
    model.load_state_dict(state_dict)
    return model


def frame_to_tensor(frame_bgr, device: torch.device) -> torch.Tensor:
    """
    Convert a BGR uint8 frame (H, W, 3) to an RGB normalized float tensor [1, 3, H, W] on device.
    Crucial: uses cv2.COLOR_BGR2RGB and .permute(2, 0, 1) to swap channels and preserve
    2D spatial arrangement. Never uses .reshape() or .view(), which silently scrambles pixels.
    """
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return (
        torch.from_numpy(frame_rgb)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .div(255.0)
        .to(device)
    )


def main():
    args = parse_args()

    # 1. Resolve and Validate Real Video Input File
    assets_dir = PROJECT_ROOT / "assets"
    if args.video:
        video_path = Path(args.video)
    else:
        video_path = find_test_video(assets_dir)

    if video_path is None or not video_path.is_file():
        print("\n" + "!" * 70)
        print("ERROR: No real video file found for testing!")
        print(f"Please place a real test video (.mp4, .mov, .avi, .mkv) in '{assets_dir}'.")
        print("Automated substitutes or marketing GIF fallbacks are strictly prohibited.")
        print("!" * 70 + "\n")
        sys.exit(1)

    # 2. Hardware & Environment Check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA device required but not available. Please verify GPU setup.")

    print("=" * 70)
    print("RVM VISUAL VERIFICATION & RECURRENT STATE INFERENCE")
    print("=" * 70)
    print(f"Device: {torch.cuda.get_device_name(0)} ({device})")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"OpenCV Version: {cv2.__version__}")
    print(f"Model Checkpoint: {args.checkpoint}")
    print(f"Input Video File: {video_path}")
    print(f"Downsample Ratio: {args.downsample_ratio}")
    print("=" * 70)

    # 3. Model Checkpoint Verification & Loading
    print("\n[Step 1/4] Loading MattingNetwork (variant='mobilenetv3')...")
    model = load_model(args.checkpoint, device, variant="mobilenetv3")
    print("[OK] Model successfully loaded into CUDA memory.")

    # 4. Open Offline Video File
    print(f"\n[Step 2/4] Opening video file via cv2.VideoCapture('{video_path.name}')...")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Failed to open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[OK] Video metadata: {width}x{height}, {fps:.2f} nominal fps, {total_frames} total frames.")

    if total_frames <= 0:
        raise ValueError("Video file reported 0 frames.")

    # Identify target frame indices for visual verification (first, middle, last)
    sample_indices = sorted(list({0, total_frames // 2, total_frames - 1}))
    print(f"[OK] Target frames selected for visual inspection: {sample_indices}")

    # Output directory setup
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Plain color background for composite visual verification: solid green [0.0, 1.0, 0.0]
    green_bg = torch.tensor([0.0, 1.0, 0.0], device=device).view(1, 3, 1, 1)

    # 5. Sequential Inference Loop
    print("\n[Step 3/4] Processing video frames sequentially...")
    print("Enforcing: torch.inference_mode(), channel permute conversion, persistent recurrent states.\n")

    rec = [None] * 4  # Initial recurrent states are None
    saved_files = []
    frame_idx = 0

    with torch.inference_mode():
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            # Conversion: BGR (H, W, 3) -> RGB -> [1, 3, H, W] float in [0.0, 1.0]
            src = frame_to_tensor(frame_bgr, device)

            # RVM recurrent forward pass
            fgr, pha, *rec = model(src, *rec, downsample_ratio=args.downsample_ratio)

            # Check if current frame is selected for visual verification
            if frame_idx in sample_indices:
                # 1. Original input frame (PNG)
                input_path = out_dir / f"frame_{frame_idx:03d}_input.png"
                cv2.imwrite(str(input_path), frame_bgr)
                saved_files.append(input_path)

                # 2. Alpha matte (pha) as grayscale PNG [0, 255]
                pha_hw = (pha[0, 0].clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
                pha_path = out_dir / f"frame_{frame_idx:03d}_pha.png"
                cv2.imwrite(str(pha_path), pha_hw)
                saved_files.append(pha_path)

                # 3. Estimated foreground (fgr) as RGB PNG
                fgr_hwc = (fgr[0].permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
                fgr_bgr = cv2.cvtColor(fgr_hwc, cv2.COLOR_RGB2BGR)
                fgr_path = out_dir / f"frame_{frame_idx:03d}_fgr.png"
                cv2.imwrite(str(fgr_path), fgr_bgr)
                saved_files.append(fgr_path)

                # 4. Quick composite over solid green background: com = fgr * pha + bg * (1 - pha)
                com = fgr * pha + green_bg * (1.0 - pha)
                com_hwc = (com[0].permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
                com_bgr = cv2.cvtColor(com_hwc, cv2.COLOR_RGB2BGR)
                com_path = out_dir / f"frame_{frame_idx:03d}_composite.png"
                cv2.imwrite(str(com_path), com_bgr)
                saved_files.append(com_path)

                print(
                    f"Saved verification frames for Frame {frame_idx:03d} "
                    f"(pha range: [{pha.min().item():.3f}, {pha.max().item():.3f}])"
                )

            frame_idx += 1

    cap.release()

    # 6. Report Saved Visual Artifacts
    print("\n[Step 4/4] Visual Verification Files Saved:")
    print("=" * 70)
    for p in saved_files:
        print(f"  -> {p.resolve()}")
    print("=" * 70)
    print(f"Total processed frames: {frame_idx}/{total_frames}")
    print("All recurrent states propagated sequentially without resets.")
    print("=" * 70)


if __name__ == "__main__":
    main()
