r"""
Global CLI entry point for Realtime Background Removal.

Completely video-agnostic and callable from any working directory.
Executes single-pass RVM inference and composites the input video
against replacement virtual backgrounds (static images and looping videos).

Usage:
    python run.py
        -> Auto-detects the latest video in assets/ (or current directory)
           and composites it against all backgrounds in assets/backgrounds/.

    python run.py <video_path_or_name>
        -> Processes any video file specified by absolute path, relative path,
           or filename inside assets/ (e.g. 'python run.py clip.mp4').
        -> Automatically resolves unquoted paths with spaces, missing extensions,
           and minor typographical variations.

    python run.py <video> --downsample-ratio 0.50 --output-dir <path>
        -> Forwards any advanced arguments to the compositing pipeline.

    python run.py --help
        -> Displays all pipeline configuration options.
"""

import difflib
import re
import sys
from pathlib import Path
from typing import List, Optional

# Dynamically establish repository root relative to this file's location
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
RVM_REPO_DIR = PROJECT_ROOT / "RobustVideoMatting"
if str(RVM_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(RVM_REPO_DIR))

from src.composite import main  # noqa: E402

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv"}


def discover_candidate_videos(search_dirs: List[Path]) -> List[Path]:
    """Discover all valid video files across search directories, sorted newest first."""
    seen = set()
    videos = []
    for d in search_dirs:
        if d.is_dir():
            for p in sorted(d.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTS:
                    resolved = p.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        videos.append(resolved)
    return videos


def tokenize_name(text: str) -> set:
    """Extract alphanumeric token set for permutation-invariant matching."""
    return set(re.findall(r"[a-zA-Z0-9]+", text.lower()))


def resolve_video_target(query: str, search_dirs: List[Path]) -> Optional[Path]:
    """
    Universally resolve an input video reference without hardcoded video names:
    1. Direct filesystem check (absolute or relative to CWD)
    2. Relative check inside each candidate directory (e.g. assets/)
    3. Extension completion (appending .mp4, .mov, etc.)
    4. Exact case-insensitive filename and stem matching
    5. Permutation-invariant token-set matching (e.g. 'man_walking' vs 'walking_man')
    6. Generic algorithmic string similarity (difflib SequenceMatcher / close matches)
    """
    clean_query = query.strip(" \"'")
    query_path = Path(clean_query).expanduser()

    # 1. Direct file check
    if query_path.is_file():
        return query_path.resolve()

    # 2. Check within search directories (e.g. assets/)
    for d in search_dirs:
        cand = (d / clean_query).resolve()
        if cand.is_file():
            return cand

    # 3. Check with video extensions appended
    for d in search_dirs:
        for ext in SUPPORTED_VIDEO_EXTS:
            cand = (d / f"{clean_query}{ext}").resolve()
            if cand.is_file():
                return cand

    # Discover all candidate video files in candidate directories
    candidates = discover_candidate_videos(search_dirs)
    if not candidates:
        return None

    target_name = query_path.name.lower()
    target_stem = query_path.stem.lower()

    # 4. Case-insensitive exact match on full name or stem
    for c in candidates:
        if c.name.lower() == target_name or c.stem.lower() == target_stem:
            return c

    # 5. Token set match (handles arbitrary word transpositions and delimiters)
    target_tokens = tokenize_name(target_stem)
    if target_tokens:
        for c in candidates:
            if target_tokens == tokenize_name(c.stem):
                print(f"[Auto-Resolved] '{clean_query}' -> '{c.name}' (token match)")
                return c

    # 6. Generic fuzzy match on full filename
    cand_names = [c.name.lower() for c in candidates]
    close_names = difflib.get_close_matches(target_name, cand_names, n=1, cutoff=0.45)
    if close_names:
        for c in candidates:
            if c.name.lower() == close_names[0]:
                print(f"[Auto-Resolved] '{clean_query}' -> '{c.name}' (fuzzy match)")
                return c

    # 6b. Generic fuzzy match on stem
    cand_stems = [c.stem.lower() for c in candidates]
    close_stems = difflib.get_close_matches(target_stem, cand_stems, n=1, cutoff=0.45)
    if close_stems:
        for c in candidates:
            if c.stem.lower() == close_stems[0]:
                print(f"[Auto-Resolved] '{clean_query}' -> '{c.name}' (fuzzy match)")
                return c

    # 6c. Best sequence matcher ratio above threshold
    best_candidate = None
    best_ratio = 0.0
    for c in candidates:
        ratio = difflib.SequenceMatcher(None, target_stem, c.stem.lower()).ratio()
        if ratio > best_ratio and ratio >= 0.45:
            best_ratio = ratio
            best_candidate = c

    if best_candidate:
        print(f"[Auto-Resolved] '{clean_query}' -> '{best_candidate.name}' (similarity: {best_ratio:.2f})")
        return best_candidate

    return None


def prepare_sys_argv() -> None:
    """
    Format and validate command-line arguments generically before delegating to main():
    - Auto-detects input video if none specified.
    - Resolves unquoted paths with spaces into a single --input argument.
    - Resolves partial filenames, typos, and extensionless queries.
    - Preserves all trailing flags and options (--downsample-ratio, --output-dir, etc.).
    """
    raw_args = sys.argv[1:]
    search_dirs = [PROJECT_ROOT / "assets", Path.cwd(), PROJECT_ROOT]

    # If --help or -h is passed, let argparse handle it directly
    if any(a in ("-h", "--help") for a in raw_args):
        return

    # If no arguments provided, auto-detect latest video
    if not raw_args:
        candidates = discover_candidate_videos(search_dirs)
        if not candidates:
            print("\n" + "!" * 75)
            print("ERROR: No input video specified and no video files found!")
            print(f"Please place a video file (.mp4, .mov, .avi, .mkv) in '{PROJECT_ROOT / 'assets'}'")
            print("or run: python run.py <path_to_video>")
            print("!" * 75 + "\n")
            sys.exit(1)
        latest_video = candidates[0]
        print(f"[Auto-Detected Input Video] Using newest video: {latest_video.name}")
        sys.argv = [sys.argv[0], "--input", str(latest_video)]
        return

    # If --input is already present in raw_args, resolve its value if necessary
    if "--input" in raw_args:
        idx = raw_args.index("--input")
        if idx + 1 < len(raw_args):
            user_input = raw_args[idx + 1]
            resolved = resolve_video_target(user_input, search_dirs)
            if resolved:
                raw_args[idx + 1] = str(resolved)
                sys.argv = [sys.argv[0]] + raw_args
                return
        return

    # Separate leading positional arguments from option flags
    pos_args = []
    opt_args = []
    found_flag = False
    for arg in raw_args:
        if arg.startswith("-"):
            found_flag = True
        if found_flag:
            opt_args.append(arg)
        else:
            pos_args.append(arg)

    if pos_args:
        # Joining positional arguments reconstructs unquoted paths with spaces
        joined_target = " ".join(pos_args)
        resolved = resolve_video_target(joined_target, search_dirs)
        if resolved:
            sys.argv = [sys.argv[0], "--input", str(resolved)] + opt_args
        else:
            candidates = discover_candidate_videos(search_dirs)
            print("\n" + "!" * 75)
            print(f"ERROR: Could not locate video file matching '{joined_target}'.")
            if candidates:
                print("Available candidate videos:")
                for c in candidates:
                    print(f"  - {c.name} ({c})")
            print("\nUsage:")
            print("  python run.py [video_file_or_path] [options]")
            print("!" * 75 + "\n")
            sys.exit(1)


if __name__ == "__main__":
    prepare_sys_argv()
    main()
