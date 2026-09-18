"""
Prediction generation script for RVM MobileNetV3 evaluation on VideoMatte 1920x1080.

Runs RVM MobileNetV3 inference on all 50 clips of VideoMatte 1920x1080, saving
predicted alpha mattes as lossless PNGs (avoiding JPEG compression artifacts).
"""

import argparse
import os
import sys
from pathlib import Path
import cv2
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RVM_REPO_DIR = PROJECT_ROOT / "RobustVideoMatting"
if str(RVM_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(RVM_REPO_DIR))

from model import MattingNetwork  # type: ignore # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate lossless PNG predictions for VideoMatte 1080p benchmark."
    )
    parser.add_argument(
        "--eval-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "eval" / "videomatte_1920x1080"),
        help="Path to extracted ground-truth dataset.",
    )
    parser.add_argument(
        "--pred-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "pred" / "videomatte_1920x1080"),
        help="Path to output predicted alpha frames.",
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
        help="Downsample ratio (0.25 for 1080p).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    eval_dir = Path(args.eval_dir)
    pred_dir = Path(args.pred_dir)
    checkpoint_path = Path(args.checkpoint)

    if not eval_dir.is_dir():
        raise FileNotFoundError(f"Evaluation directory not found: {eval_dir}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA device required.")

    print("=" * 70)
    print("RVM PREDICTION GENERATOR (LOSSLESS PNG)")
    print("=" * 70)
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Eval Dir: {eval_dir}")
    print(f"Pred Dir: {pred_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Downsample Ratio: {args.downsample_ratio}")
    print("=" * 70)

    print("\nLoading MattingNetwork (variant='mobilenetv3')...")
    model = MattingNetwork(variant="mobilenetv3").eval().to(device)
    state_dict = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(state_dict)
    print("[OK] Model weights loaded successfully.")

    datasets = ["videomatte_motion", "videomatte_static"]
    total_clips = sum(len([c for c in (eval_dir / ds).iterdir() if c.is_dir()]) for ds in datasets if (eval_dir / ds).is_dir())
    print(f"\nProcessing {total_clips} clips across {datasets}...")

    with torch.inference_mode():
        for ds in datasets:
            ds_path = eval_dir / ds
            if not ds_path.is_dir():
                continue

            clips = sorted([c for c in ds_path.iterdir() if c.is_dir()])
            for clip in tqdm(clips, desc=f"Predicting {ds}"):
                com_dir = clip / "com"
                out_pha_dir = pred_dir / ds / clip.name / "pha"
                out_pha_dir.mkdir(parents=True, exist_ok=True)

                framenames = sorted([f.name for f in com_dir.iterdir() if f.suffix.lower() in [".jpg", ".png"]])
                
                # Check if all lossless PNG frames already exist
                png_framenames = [os.path.splitext(f)[0] + ".png" for f in framenames]
                if all((out_pha_dir / f).exists() for f in png_framenames):
                    continue

                rec = [None] * 4  # Recurrent states initialized to None at the start of each clip
                for fname in framenames:
                    frame_path = com_dir / fname
                    frame_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
                    if frame_bgr is None:
                        raise IOError(f"Could not read frame: {frame_path}")

                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    src = (
                        torch.from_numpy(frame_rgb)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .float()
                        .div(255.0)
                        .to(device)
                    )

                    fgr, pha, *rec = model(src, *rec, downsample_ratio=args.downsample_ratio)

                    # Save predicted alpha matte as lossless PNG
                    pha_hw = (pha[0, 0].clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
                    out_filename = os.path.splitext(fname)[0] + ".png"
                    out_path = out_pha_dir / out_filename
                    cv2.imwrite(str(out_path), pha_hw)

    print("\n[OK] Lossless PNG prediction generation completed successfully.")


if __name__ == "__main__":
    main()
