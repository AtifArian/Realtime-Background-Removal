"""
Convenience entry point for Realtime Background Removal.

Usage:
    python run.py
        -> Automatically detects any video placed in assets/ and composites it
           against all backgrounds in assets/backgrounds/.

    python run.py path/to/my_video.mp4
        -> Processes a specific video file.

    python run.py --help
        -> Displays all advanced options (downsample-ratio, custom backgrounds, etc.).
"""

import sys
from pathlib import Path

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.composite import main

if __name__ == "__main__":
    # Convenience shortcut: python run.py path/to/video.mp4
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        sys.argv = [sys.argv[0], "--input", sys.argv[1]]
    main()
