# Realtime Background Removal: Systems Study Invariants & Guardrails

## 1. Input/Output Model & Vocabulary Invariants
- **File-to-File Only:** Input must always be a video FILE (`.mp4`, `.mov`, `.avi`, `.mkv`), read via `cv2.VideoCapture(file_path)` or `av`/`pims`. Output is always a saved video file and/or saved frames.
- **Strictly No Live Devices:** Never introduce `cv2.VideoCapture(0)`, camera-specific resolution negotiation, live preview windows (`cv2.imshow`), or dropped-frame live device handling.
- **Throughput Labeling:** All FPS metrics must be explicitly labeled as **"offline file throughput"**, never "live FPS", real-time frame rates, or camera-to-screen latency.

## 2. Benchmark Timing & Accounting Invariants
- **100% Programmatic Reconciliation:** In any timing report or performance breakdown, all sub-stages (model initialization, frame decoding, tensor preprocessing, GPU forward pass, host<->device transfers, blending arithmetic, video encoding, file verification, and strip rendering) must be measured by the script itself.
- **Zero Discrepancy Standard:** Never perform manual mental arithmetic or transcribe approximate numbers in text summaries. The sum of all measured components + residual overhead must equal total wall clock time with 0.000s discrepancy.
- **Isolate Data Transfers:** Always separate memory bandwidth/PCIe transfers (prediction caching, GPU reloading) from pure compute (model inference, blending math) and disk I/O (encoding, decoding).

## 3. Video Decoding & Frame Count Robustness
- **Never Trust Container Header Frame Count:** Video container metadata (`cv2.CAP_PROP_FRAME_COUNT`) frequently differs from actual decodable frames (e.g. nominal 300 frames vs 297 actual frames).
- **Dynamic Stream Tracking:** Always key target sample indices (first, middle, last) against actual decoded frames (`actual_frames - 1`), never against nominal container metadata, preventing `KeyError` or index out-of-range failures.

## 4. Defensive CLI & Path Handling on Windows
- **Handle Unquoted Paths with Spaces:** CLI entry points (e.g. `run.py`) must be defensive against unquoted paths passed from PowerShell/CMD by checking if joining positional tokens (`" ".join(sys.argv[1:])`) resolves to an existing file.
- **Zero-Flag Convenience:** Provide sensible defaults: when invoked with zero arguments, auto-detect the latest video in `assets/` and auto-target `results/composite_<stem>/`.

## 5. Clean Git Hygiene for Research Repositories
- **No Embedded Gitlinks:** External repositories cloned for reference (such as `RobustVideoMatting/`) must be ignored in `.gitignore` and never committed as bare gitlinks.
- **Ignore Heavy Artifacts:** Never commit model binaries (`*.pth`), raw evaluation datasets (`data/`), output MP4s, or large generated comparison strip PNGs. Maintain empty directory structures in Git using `.gitkeep`.
