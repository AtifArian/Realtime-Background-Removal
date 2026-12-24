"""
Command-line entry point for Realtime Background Removal.

    python run.py                          newest video in assets/ (or the current directory)
    python run.py clip.mp4                 by path, or by name inside assets/
    python run.py my clip.mp4              unquoted spaces are fine
    python run.py clip.mp4 --downsample-ratio 0.25 --output-dir out/
    python run.py --help                   all options

Works from any directory. A name that does not match a video exactly (ignoring case,
extension optional) is an error with suggestions, never a guess.
"""

import difflib
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv"}


def discover_candidate_videos(search_dirs: List[Path]) -> List[Path]:
    """List video files directory by directory, newest first within each."""
    videos = []
    for d in search_dirs:
        if d.is_dir():
            found = [p.resolve() for p in d.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTS]
            videos += sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)
    return list(dict.fromkeys(videos))


def resolve_video_target(query: str, search_dirs: List[Path]) -> Optional[Path]:
    """
    Resolve a path (absolute, or relative to the CWD or a search directory), or a bare
    file name with optional extension, ignoring case. Returns None if nothing matches.
    """
    query = query.strip(" \"'")
    path = Path(query).expanduser()
    for candidate in [path, *(d / path for d in search_dirs)]:
        if candidate.is_file():
            return candidate.resolve()

    # Only bare names are looked up: a wrong folder must not match a same-named video elsewhere
    if path.name == query:
        for video in discover_candidate_videos(search_dirs):
            if query.lower() in (video.name.lower(), video.stem.lower()):
                return video
    return None


def exit_not_found(query: str, search_dirs: List[Path]) -> None:
    names = [v.name for v in discover_candidate_videos(search_dirs)]
    message = f"ERROR: Video not found: '{query}'"
    close = difflib.get_close_matches(Path(query).name, names, n=1)
    if close:
        message += f"\nDid you mean '{close[0]}'?"
    if names:
        message += "\nAvailable videos:\n" + "\n".join(f"  - {n}" for n in names)
    sys.exit(message)


def prepare_sys_argv() -> None:
    """Rewrite sys.argv so the input video is always an explicit, existing --input path."""
    args = sys.argv[1:]
    search_dirs = [PROJECT_ROOT / "assets", Path.cwd(), PROJECT_ROOT]

    if "-h" in args or "--help" in args:
        return

    if not args:
        candidates = discover_candidate_videos(search_dirs)
        if not candidates:
            sys.exit(
                f"ERROR: No input video given and none found in '{PROJECT_ROOT / 'assets'}'.\n"
                "Usage: python run.py [video] [options]"
            )
        print(f"Using newest video: {candidates[0].name}")
        sys.argv[1:] = ["--input", str(candidates[0])]
        return

    if "--input" in args and args[-1] != "--input":
        value = args.index("--input") + 1
        resolved = resolve_video_target(args[value], search_dirs) or exit_not_found(args[value], search_dirs)
        args[value] = str(resolved)
        sys.argv[1:] = args
        return

    # Leading words before the first flag are the video name; joining restores unquoted spaces
    first_flag = next((i for i, a in enumerate(args) if a.startswith("-")), len(args))
    if first_flag:
        query = " ".join(args[:first_flag])
        resolved = resolve_video_target(query, search_dirs) or exit_not_found(query, search_dirs)
        sys.argv[1:] = ["--input", str(resolved), *args[first_flag:]]


if __name__ == "__main__":
    prepare_sys_argv()
    # Imported late so that input errors are reported before PyTorch loads
    from src.composite import main

    main()
