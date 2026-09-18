r"""
Convenience entry point for Realtime Background Removal.

Usage:
    python run.py
        -> Automatically detects the latest video in assets/ (e.g. man_walking.mp4)
           and composites it against all backgrounds in assets/backgrounds/.

    python run.py man_walking.mp4
    python run.py "assets/man_walking.mp4"
    python run.py E:\463 Project - 22201230\assets\man_walking.mp4
        -> Processes the specified video file (even if unquoted with spaces).

    python run.py --help
        -> Displays all advanced options.
"""

import sys
from pathlib import Path

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.composite import main

if __name__ == "__main__":
    # If positional arguments are given (without -- flags)
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        raw_args = sys.argv[1:]
        # 1. Check if joining all arguments reconstructs an unquoted path with spaces
        joined = " ".join(raw_args)
        if Path(joined).is_file():
            sys.argv = [sys.argv[0], "--input", joined]
        # 2. Check if joining resolves inside assets/
        elif (PROJECT_ROOT / "assets" / joined).is_file():
            sys.argv = [sys.argv[0], "--input", str(PROJECT_ROOT / "assets" / joined)]
        # 2b. Check if user wrote walking_man instead of man_walking
        elif (PROJECT_ROOT / "assets" / joined.replace("walking_man", "man_walking")).is_file():
            sys.argv = [sys.argv[0], "--input", str(PROJECT_ROOT / "assets" / joined.replace("walking_man", "man_walking"))]
        # 3. Check if first argument is an existing file
        elif Path(raw_args[0]).is_file():
            sys.argv = [sys.argv[0], "--input", raw_args[0]] + raw_args[1:]
        # 4. Check if first argument is a filename in assets/
        elif (PROJECT_ROOT / "assets" / raw_args[0]).is_file():
            sys.argv = [sys.argv[0], "--input", str(PROJECT_ROOT / "assets" / raw_args[0])] + raw_args[1:]
        # 4b. Check alias for first argument
        elif (PROJECT_ROOT / "assets" / raw_args[0].replace("walking_man", "man_walking")).is_file():
            sys.argv = [sys.argv[0], "--input", str(PROJECT_ROOT / "assets" / raw_args[0].replace("walking_man", "man_walking"))] + raw_args[1:]

    main()
