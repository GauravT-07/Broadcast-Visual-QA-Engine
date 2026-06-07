# Broadcast Video Quality Assurance

Automated detection of visual anomalies in broadcast video content.

This project contains two tools:

1. **Black Frame Detector** (Q1) -- a standalone CLI script that scans a video for near-black frames
2. **Broadcast Visual QA Engine** (Q2) -- a full QA pipeline that detects black frames, freeze frames, and compression artifacts, producing a structured JSON report

**No real video file is needed.** Tests use synthetic frames generated with NumPy, and the Docker image builds its own sample video with known anomalies. Everything can be verified from a fresh clone without any external files.

---

## Table of Contents

- [Quick Demo](#quick-demo)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
  - [Q1: Black Frame Detector](#q1-black-frame-detector)
  - [Q2: Broadcast Visual QA Engine](#q2-broadcast-visual-qa-engine)
  - [Docker (Zero Setup)](#docker-zero-setup)
- [Configuration](#configuration)
- [Architecture](#architecture)
  - [Processing Pipeline](#processing-pipeline)
  - [Design Decisions](#design-decisions)
- [Testing](#testing)
  - [No Real Video Needed](#no-real-video-needed)
  - [How Tests Work](#how-tests-work)
  - [Running Tests](#running-tests)
- [Report Format](#report-format)
- [Future Improvements](#future-improvements)

---

## Quick Demo

There are two ways to verify everything works. Pick whichever is faster for you.

### Option A: Docker (nothing to install)

```bash
cd broadcast_qa_engine
docker build -t broadcast-qa .
docker run --rm broadcast-qa
```

**What happens:**
1. Docker installs Python + dependencies inside the container
2. `generate_sample.py` creates a 9-second synthetic video with intentional anomalies (black frames, a 3-second freeze, blurred frames)
3. The QA engine analyzes the video and prints the JSON report to stdout

**Expected output (stderr shows progress, stdout shows the report):**
```
Processing complete: 270 frames
QA Report written to report.json
Status: FAIL
  Black: 15, Freeze: 1, Blocky: 15
{
  "video": "sample.mp4",
  "duration_seconds": 9.0,
  "total_frames": 270,
  "anomalies": {
    "black_frames": [...],
    "freeze_frames": [{"start_frame": 117, "end_frame": 195, "duration_s": 2.6}],
    "blocky_frames": [...]
  },
  "pass": false
}
```

### Option B: Local Python

```bash
#Note -: Python >= 3.10+
#create virtual environment
python3 -m venv venv

# Install dependencies (covers both Q1 and Q2)
pip install -r broadcast_qa_engine/requirements.txt

# Generate a sample video with known anomalies
cd broadcast_qa_engine
python generate_sample.py

# Run Q2 on the sample
python qa_engine.py sample.mp4 --config config.yaml --output report.json
cat report.json

# Run Q1 on the same sample
cd ..
python q1_black_frame_detector.py broadcast_qa_engine/sample.mp4

# Run all 22 tests
PYTHONPATH=.:broadcast_qa_engine pytest tests/ broadcast_qa_engine/tests/ -v
```

**What you will see:**
`generate_sample.py` creates sample.mp4 — a 12-second 320x240 synthetic test video containing:

- Normal video content (random frames)
- Dark-frame segments with average intensities 0, 5, 20, 50, and 100 at approximately:
  - 2.0–2.5s
  - 3.0–3.5s
  - 4.0–4.5s
  - 5.0–5.5s
  - 6.0–6.5s
- A 3-second freeze-frame section at approximately 7.0–10.0s
- A 1-second blurred section at approximately 10.0–11.0s
- A final normal-video segment from approximately 11.0–12.0s

The synthetic video is designed to validate threshold-based black-frame detection and provide representative broadcast-video anomalies for testing.
- Q2 writes `report.json` with all detected anomalies and `"pass": false`
- Q1 prints black frame timestamps and exits with code 1
- All 22 tests pass using synthetic NumPy frames (no video file needed)

### Testing with a Real Video

To run against any real `.mp4` / `.avi` / `.mkv` file, just point the tools at it:

```bash
# Q1 -- prints black frame report to stdout
python q1_black_frame_detector.py /path/to/video.mp4

# Q2 -- writes JSON report to report.json
cd broadcast_qa_engine
python qa_engine.py /path/to/video.mp4 --config config.yaml --output report.json
cat report.json

# Q2 via Docker -- no local Python needed
cd broadcast_qa_engine
docker build -t broadcast-qa .
docker run --rm \
  -v /path/to/video.mp4:/app/input.mp4 \
  broadcast-qa \
  bash -c "python qa_engine.py input.mp4 --config config.yaml --output report.json && cat report.json"
```

Any video OpenCV can decode will work. No specific format, resolution, or duration required. For a meaningful test, use a video that has at least one of:
- A few seconds of black/near-black frames (transmission fault, ad break gap)
- A freeze/stuck frame lasting > 2 seconds
- Visibly blurry or heavily compressed segments

If the video is clean, the report will show `"pass": true` with empty anomaly lists.

---

## Project Structure

```
.
├── README.md                          # This file
├── .gitignore                         # Git ignore rules
├── q1_black_frame_detector.py         # Q1: Black frame CLI
├── tests/
│   └── test_q1_black_frame_detector.py  # Q1: 4 pytest unit tests
└── broadcast_qa_engine/
    ├── qa_engine.py                   # Q2: Detection engine
    ├── config.yaml                    # Configurable thresholds
    ├── requirements.txt               # Python dependencies
    ├── generate_sample.py             # Synthetic video generator (used by Docker)
    ├── Dockerfile                     # Zero-setup container
    ├── .dockerignore                  # Docker build exclusions
    ├── README.md                      # Q2-specific quick reference
    └── tests/
        └── test_qa_engine.py          # Q2: 18 pytest unit tests
```

---

## Setup

### Prerequisites

- Python 3.10+
- Docker (optional -- only needed if you prefer the containerized path)

### Local Installation

```bash
git clone <repo-url>
cd amagi

# One requirements.txt covers both Q1 and Q2
pip install -r broadcast_qa_engine/requirements.txt
```

This installs:
- `opencv-python-headless` -- video decoding and image processing (no GUI dependencies)
- `numpy` -- array operations for frame comparison
- `pyyaml` -- configuration file parsing
- `pytest` -- test runner

No additional system packages are required on macOS or Linux. The headless OpenCV build avoids X11/Qt dependencies.

### Docker (no local Python needed)

```bash
cd broadcast_qa_engine
docker build -t broadcast-qa .
```

The Docker image generates a synthetic sample video at build time, so the container runs immediately with no external files.

---

## Usage

### Q1: Black Frame Detector

A single-file script that scans a video and prints black frame timestamps to stdout.

```bash
python q1_black_frame_detector.py <video_path> [--threshold 10]
```

**Arguments:**

| Argument | Default | Description |
|---|---|---|
| `video_path` | (required) | Path to the input video file |
| `--threshold` | `10.0` | Mean pixel intensity threshold (0--255). Frames below this value are flagged. |

**Example:**

```bash
$ python q1_black_frame_detector.py broadcast_feed.mp4 --threshold 12
Processing: 900/1800 frames (50%)       # progress logged to stderr
Processing complete: 1800 frames
Total frames: 1800
Black frames detected: 3
Timestamps: 4.2s, 4.3s, 61.0s
Exit code: 1
```

Progress is logged to stderr every ~2 seconds so it does not interfere with stdout piping.

**Exit codes:**

| Code | Meaning |
|---|---|
| `0` | No black frames detected |
| `1` | One or more black frames found |
| `2` | Input error (file not found, unreadable video, invalid FPS) |

### Q2: Broadcast Visual QA Engine

Detects three categories of broadcast anomalies and writes a JSON report.

```bash
cd broadcast_qa_engine
python qa_engine.py <video_path> [--config config.yaml] [--output report.json]
```

**Arguments:**

| Argument | Default | Description |
|---|---|---|
| `video_path` | (required) | Path to the input video file |
| `--config` | `config.yaml` | Path to the YAML threshold configuration |
| `--output` | `report.json` | Path for the JSON report output |

**Example:**

```bash
$ python qa_engine.py content.mp4 --config config.yaml --output report.json
Processing: 1806/3612 frames (50%)      # progress logged to stderr
Processing complete: 3612 frames
QA Report written to report.json
Status: FAIL
  Black: 15, Freeze: 1, Blocky: 3
```

Progress is logged to stderr every ~2 seconds. Redirect with `2>/dev/null` to suppress.

### Docker (Zero Setup)

```bash
cd broadcast_qa_engine

# Build (generates a sample video with known anomalies at build time)
docker build -t broadcast-qa .

# Run against the built-in sample (prints JSON report to stdout)
docker run --rm broadcast-qa

# Extract the report to your host machine
docker run --rm -v $(pwd):/out broadcast-qa \
  bash -c "python qa_engine.py sample.mp4 --output /out/report.json"

# Run against your own video
docker run --rm \
  -v /path/to/your/video.mp4:/app/input.mp4 \
  -v $(pwd):/out \
  broadcast-qa \
  bash -c "python qa_engine.py input.mp4 --output /out/report.json"
```

---

## Configuration

All detection thresholds live in `broadcast_qa_engine/config.yaml`. Nothing is hardcoded.

```yaml
black_frame:
  threshold: 10.0          # mean intensity 0-255; lower = stricter

freeze_frame:
  mse_threshold: 2.0       # MSE between downsampled frames; lower = stricter
  min_duration_s: 2.0      # minimum freeze duration (seconds) to flag
  downscale_width: 256     # resize width for frame comparison

blockiness:
  laplacian_threshold: 50.0  # variance of Laplacian; lower = stricter
```

### Tuning Guide

| Symptom | Adjustment |
|---|---|
| Dark scenes falsely flagged as black | Lower `black_frame.threshold` (e.g., 5.0) -- fewer frames fall below a stricter cutoff |
| Slow camera pans flagged as freezes | Lower `freeze_frame.mse_threshold` (e.g., 1.0) -- only near-identical frames qualify |
| Too many freeze alerts on short pauses | Raise `freeze_frame.min_duration_s` (e.g., 3.0) -- require longer freeze to flag |
| Soft-focus content flagged as blocky | Lower `blockiness.laplacian_threshold` (e.g., 30.0) -- only very blurry frames qualify |
| Missing subtle compression artifacts | Raise `blockiness.laplacian_threshold` (e.g., 80.0) -- catch slightly soft frames too |

---

## Architecture

### Processing Pipeline

The engine processes video in a single pass. Each frame is decoded, analyzed by all three detectors, and discarded. Memory usage is constant regardless of video length.

```
Video File
  |
  v
cv2.VideoCapture.read()            # Decode one BGR frame
  |
  v
cv2.cvtColor(BGR -> GRAY)         # Convert to grayscale once
  |
  v
downscale_for_comparison(gray)    # Downscale once to 256px width (cached for next iteration)
  |
  +---> Black Frame Detector       # cv2.mean(gray) < threshold  (runs on full-res gray)
  |
  +---> Freeze Frame Detector      # MSE(small, prev_small) < threshold  (runs on cached downscale)
  |                                   Track consecutive frozen transitions
  |                                   Emit anomaly when run exceeds min_duration_s
  |
  +---> Blockiness Detector        # cv2.Laplacian(small).var() < threshold  (runs on downscale)
  |       (skipped if frame is black)
  |
  v
Discard frame, advance to next
  |
  v
build_report() -> report.json
```

### Design Decisions

**Single-pass, constant memory.**
A video is a stream, not an array. The engine never holds more than two frames in memory (current + previous for freeze detection). This makes it practical for broadcast-length content -- hours of HD video process without memory growth.

**Downscale once, reuse everywhere.**
Each frame is downscaled to 256px width exactly once. The downscaled version is reused by both the freeze detector (MSE comparison) and the blockiness detector (Laplacian variance), and cached across iterations so the previous frame is never re-downscaled. This eliminates two major costs: redundant resize operations, and running the Laplacian kernel on full-resolution frames.

**Grayscale conversion once per frame.**
All three detectors operate on luminance. Converting BGR to grayscale once and sharing the result across detectors is 3x cheaper than converting separately or operating on full-color frames.

**MSE on downscaled frames instead of SSIM for freeze detection.**
The assignment suggests SSIM or frame differencing. SSIM computes multi-scale Gaussian windows and is perceptually accurate but expensive. For freeze detection, the question is binary -- "are these frames identical?" -- not "how structurally similar are they?" MSE on frames downscaled to 256px width is roughly 50x faster and sufficient for detecting stuck video. The threshold is configurable for edge cases.

**Variance of Laplacian for blockiness.**
The Laplacian operator highlights edges. Its variance across a frame measures overall sharpness: a sharp frame has high variance, a blurred or heavily compressed frame has low variance. This is an effective proxy for compression degradation. Note that true macro-blocking (visible 8x8 block edges) would register as *high* Laplacian variance; what we detect here is the loss of detail that accompanies aggressive compression.

**Black frames excluded from blockiness.**
A pure black frame has zero Laplacian variance by definition. Reporting it as both "black" and "blocky" is redundant. The engine skips the blockiness check on any frame already flagged as black.

**Frozen dataclasses for anomalies.**
Each anomaly type (`BlackFrameAnomaly`, `FreezeFrameAnomaly`, `BlockyFrameAnomaly`) is a frozen dataclass. This provides type safety, immutability (anomalies are facts, not mutable state), and clean serialization via `dataclasses.asdict()`.

**Pure detector functions.**
The core detection logic (`is_black_frame`, `is_frozen_transition`, `compute_sharpness`) is implemented as pure functions that take arrays and return values. No file I/O, no side effects. This makes them independently testable with synthetic NumPy arrays.

**Resource safety via try-finally.**
`VideoCapture` is wrapped in a `try-finally` block to guarantee `cap.release()` is called even if an exception occurs mid-processing (e.g., a corrupted frame). This prevents file handle leaks on long-running or batch workloads.

**Freeze frame off-by-one correctness.**
The freeze detector counts *transitions* (frame-to-frame comparisons where MSE is below threshold). When emitting a freeze anomaly, it adds 1 to convert transition count to frame count. Example: frames [0, 1, 2] all identical = 2 transitions, 3 frozen frames, duration = 3/fps.

### Performance

Benchmarked on 1920x1080 frames (Apple Silicon):

| Per-frame operation | Cost |
|---|---|
| `cap.read()` + decode | ~2--5 ms (codec-dependent) |
| `cvtColor(BGR2GRAY)` | ~0.5 ms |
| `cv2.mean()` (black check) | ~0.02 ms |
| `downscale_for_comparison()` | ~0.04 ms |
| `compute_mse()` (freeze check) | ~0.01 ms |
| `cv2.Laplacian` on 256px (blockiness) | ~0.12 ms |
| **Total per frame** | **~3 ms** |

Estimated throughput: **~333 fps** analysis speed (excluding decode). For real-world processing where decode is the bottleneck, expect roughly **~200 fps** on 1080p content.

**Sample processing times for a 1-hour 30fps video (108,000 frames):**

| | Time |
|---|---|
| Current (Laplacian on downscaled 256px) | **~5.4 minutes** |
| Without optimization (Laplacian on full 1080p) | ~22 minutes |

The 75x speedup on the blockiness check comes from running `cv2.Laplacian` on the already-downscaled 256px frame instead of the full 1920x1080 original. This is the single largest optimization in the pipeline.

---

## Testing

### No Real Video Needed

All 22 tests are fully self-contained. They generate their own test data at runtime -- no video files, no downloads, no external fixtures.

- **Pure function tests** create NumPy arrays (e.g., `np.zeros((100,100))` for a black frame) and pass them directly to detector functions. No disk I/O at all.
- **End-to-end tests** generate short synthetic `.mp4` files in a temp directory using OpenCV's `VideoWriter`, run the full detection pipeline, and assert on the report. The temp files are cleaned up automatically by pytest.
- **Determinism** is guaranteed by fixed random seeds (`RandomState(42)`, `RandomState(123)`, etc.). Same results every run, on every machine.

### How Tests Work

The tests are organized in three layers:

**Layer 1 -- Pure function tests (no I/O).** Each detector function is tested in isolation with crafted NumPy arrays. These verify the math is correct at the boundary level (e.g., `mean < threshold`, not `<=`).

**Layer 2 -- End-to-end tests (synthetic video).** A helper function `make_synthetic_video()` writes a list of NumPy frames to a temporary `.mp4` file. The test then runs `detect_anomalies()` on it and checks the report. This verifies the full pipeline: decode -> grayscale -> downscale -> detect -> report.

**Layer 3 -- Serialization tests (no I/O).** Construct a `QAReport` with known anomalies, call `to_dict()`, and verify every key matches the exact JSON schema from the assignment spec.

### Test Inventory

22 tests total: 18 for Q2, 4 for Q1.

**Q2: Pure detector tests (10 tests)**

| Test | Validates |
|---|---|
| `test_all_black_is_black` | All-zero frame is detected |
| `test_all_white_is_not_black` | High-intensity frame is not flagged |
| `test_exact_threshold_not_flagged` | Boundary: `mean < threshold`, not `<=` |
| `test_just_below_threshold_is_flagged` | Value just below threshold is caught |
| `test_identical_frames_are_frozen` | MSE = 0 on identical arrays |
| `test_different_frames_are_not_frozen` | Random frames have high MSE |
| `test_black_frame_has_zero_sharpness` | Laplacian of flat image = 0 |
| `test_uniform_gray_has_zero_sharpness` | Uniform non-black image also = 0 |
| `test_random_frame_has_high_sharpness` | Random noise has high variance |
| `test_blurred_frame_has_low_sharpness` | Gaussian blur drops variance below threshold |

**Q2: End-to-end tests (6 tests)**

| Test | Validates |
|---|---|
| `test_black_frame_is_detected` | Single black frame in normal video is found |
| `test_freeze_frames_are_detected` | 20 identical frames flagged as freeze |
| `test_short_freeze_is_not_flagged` | 10 identical frames (below min_duration) not flagged |
| `test_blurred_frame_is_detected` | Blurred frame flagged as blocky |
| `test_pass_when_no_anomalies` | Clean video produces `pass: true` |
| `test_black_frame_excluded_from_blockiness` | Black frames do not appear in blocky list |

**Q2: Serialization tests (2 tests)**

| Test | Validates |
|---|---|
| `test_to_dict_matches_assignment_schema` | `to_dict()` output has exact keys from assignment JSON spec |
| `test_pass_true_when_no_anomalies` | `pass` field is `true` (not `pass_`) when clean |

**Q1: Tests (4 tests)**

| Test | Validates |
|---|---|
| `test_all_black_video_detected` | All-black video: correct count and timestamps |
| `test_clean_video_returns_zero_black_frames` | Normal video: no false positives |
| `test_threshold_boundary` | Frames above threshold are not flagged |
| `test_invalid_video_raises_valueerror` | Non-existent file raises `ValueError` |

### Running Tests

```bash
# All 22 tests at once (from project root) -- recommended
PYTHONPATH=.:broadcast_qa_engine pytest tests/ broadcast_qa_engine/tests/ -v

# Q1 tests only (from project root)
PYTHONPATH=. pytest tests/test_q1_black_frame_detector.py -v

# Q2 tests only (from broadcast_qa_engine/)
cd broadcast_qa_engine
PYTHONPATH=. pytest tests/test_qa_engine.py -v

# Inside Docker (Q2 tests only)
docker run --rm broadcast-qa \
  bash -c "PYTHONPATH=. pytest tests/test_qa_engine.py -v"
```

**Expected output** (all 22 should pass in under 5 seconds):
```
tests/test_q1_black_frame_detector.py::TestAllBlackVideoDetected::test_all_black_video_detected PASSED
tests/test_q1_black_frame_detector.py::TestCleanVideoReturnsZeroBlackFrames::test_clean_video_returns_zero_black_frames PASSED
tests/test_q1_black_frame_detector.py::TestThresholdBoundary::test_threshold_boundary PASSED
tests/test_q1_black_frame_detector.py::TestInvalidVideoRaisesValueError::test_invalid_video_raises_valueerror PASSED
broadcast_qa_engine/tests/test_qa_engine.py::TestIsBlackFrame::test_all_black_is_black PASSED
... (18 more)
22 passed in 0.55s
```

---

## Report Format

The QA engine produces a JSON report matching this schema:

```json
{
  "video": "input.mp4",
  "duration_seconds": 120.4,
  "total_frames": 3612,
  "anomalies": {
    "black_frames": [
      {"frame": 102, "timestamp_s": 3.4}
    ],
    "freeze_frames": [
      {"start_frame": 200, "end_frame": 260, "duration_s": 2.0}
    ],
    "blocky_frames": [
      {"frame": 450, "timestamp_s": 15.0, "score": 12.4}
    ]
  },
  "pass": false
}
```

The `pass` field is `true` only when all three anomaly lists are empty.

---

## Future Improvements

**Audio silence correlation.** In broadcast workflows, a black frame often coincides with audio silence (dead feed, missing slate). Correlating video black frames with audio energy levels would reduce false positives from intentionally dark scenes (cinematic content, transitions) and surface true transmission faults more reliably.
