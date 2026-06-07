# Broadcast Visual QA Engine

A lightweight Python CLI tool that detects broadcast anomalies in video files using OpenCV. It checks for:

1. **Black Frames** — frames with very low average brightness
2. **Freeze Frames** — consecutive visually identical frames lasting longer than a threshold
3. **Blockiness / Compression Artifacts** — frames with low sharpness (variance of Laplacian)

## Project Structure

```
broadcast_qa_engine/
├── qa_engine.py           # Main detection script
├── config.yaml            # Configurable thresholds
├── requirements.txt       # Python dependencies
├── generate_sample.py     # Synthetic video generator for Docker
├── tests/
│   └── test_qa_engine.py  # Pytest unit tests (18 tests, synthetic frames)
├── Dockerfile             # Zero-setup container
├── .dockerignore          # Excludes cache dirs from image
└── README.md              # This file
```

## Quick Start

### Local Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Run on a video file
python qa_engine.py input.mp4 --config config.yaml --output report.json
```

Progress is logged to **stderr** every 2 seconds. The final status summary goes to **stdout**.

```bash
# See only the report (no progress)
python qa_engine.py input.mp4 --config config.yaml --output report.json 2>/dev/null
```

### Docker (Zero Setup)

```bash
# Build the image
docker build -t broadcast-qa .

# Run — prints the JSON report to stdout
docker run --rm broadcast-qa

# See only the JSON (no progress logs)
docker run --rm broadcast-qa 2>/dev/null
```

## Output

`report.json` follows this schema:

```json
{
  "video": "input.mp4",
  "duration_seconds": 120.4,
  "total_frames": 3612,
  "anomalies": {
    "black_frames": [{"frame": 102, "timestamp_s": 3.4}],
    "freeze_frames": [{"start_frame": 200, "end_frame": 260, "duration_s": 2.0}],
    "blocky_frames": [{"frame": 450, "timestamp_s": 15.0, "score": 12.4}]
  },
  "pass": false
}
```

`pass` is `true` only when zero anomalies are detected.

## Tuning Thresholds

Edit `config.yaml` to adjust sensitivity:

```yaml
black_frame:
  threshold: 10.0          # 0-255; lower = stricter (fewer black frames flagged)

freeze_frame:
  mse_threshold: 2.0       # MSE between downsampled frames; lower = stricter
  min_duration_s: 2.0      # minimum seconds of freeze to flag
  downscale_width: 256     # resize width for comparison (performance vs accuracy)

blockiness:
  laplacian_threshold: 50.0  # variance of Laplacian; lower = stricter
```

**Tips:**
- If you see false positives on freeze frames during slow pans, lower `mse_threshold`.
- If blockiness is too noisy on soft-focus content, lower `laplacian_threshold`.
- `downscale_width` trades speed for precision; 256 is a good default for HD content.

## Running Tests

```bash
# Q2 tests (18 tests)
PYTHONPATH=. pytest tests/test_qa_engine.py -v

# Q1 tests (4 tests) — run from project root
PYTHONPATH=. pytest ../tests/test_q1_black_frame_detector.py -v
```

Tests use synthetic NumPy frames — no real video files required.

## If I Had More Time

**Audio silence detection** — In broadcast QA, a black frame often coincides with audio silence (e.g., a dead feed). Adding an audio track analyzer to correlate video black frames with silent audio would make the tool much more robust and reduce false positives from intentional dark scenes.
