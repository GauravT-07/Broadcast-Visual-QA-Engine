#!/usr/bin/env python3
"""
Broadcast Visual QA Engine

Detects broadcast anomalies in video files:
  1. Black frames
  2. Freeze frames
  3. Blockiness / compression artifacts

Outputs a JSON report with detected anomalies and a pass/fail verdict.

Usage:
    python qa_engine.py <video_path> [--config config.yaml] [--output report.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Typed data structures (replace raw dicts)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BlackFrameAnomaly:
    frame: int
    timestamp_s: float


@dataclass(frozen=True)
class FreezeFrameAnomaly:
    start_frame: int
    end_frame: int          # exclusive
    duration_s: float


@dataclass(frozen=True)
class BlockyFrameAnomaly:
    frame: int
    timestamp_s: float
    score: float


@dataclass
class QAReport:
    video: str
    duration_seconds: float
    total_frames: int
    anomalies: dict = field(default_factory=dict)
    pass_: bool = True      # renamed to avoid keyword collision

    def to_dict(self) -> dict:
        """Serialize to the exact JSON schema required by the assignment."""
        return {
            "video": self.video,
            "duration_seconds": self.duration_seconds,
            "total_frames": self.total_frames,
            "anomalies": {
                "black_frames": [asdict(a) for a in self.anomalies.get("black_frames", [])],
                "freeze_frames": [asdict(a) for a in self.anomalies.get("freeze_frames", [])],
                "blocky_frames": [asdict(a) for a in self.anomalies.get("blocky_frames", [])],
            },
            "pass": self.pass_,
        }


# ---------------------------------------------------------------------------
# Pure detector functions (no OpenCV I/O)
# ---------------------------------------------------------------------------

def is_black_frame(gray: np.ndarray, threshold: float) -> bool:
    """Return True if the grayscale frame's mean pixel value is below threshold."""
    return cv2.mean(gray)[0] < threshold


def compute_mse(current: np.ndarray, previous: np.ndarray) -> float:
    """Mean squared error between two same-shaped arrays."""
    return float(np.mean((current.astype(float) - previous.astype(float)) ** 2))


def downscale_for_comparison(gray: np.ndarray, target_width: int) -> np.ndarray:
    """Resize grayscale frame to a fixed width for fast MSE comparison."""
    h, w = gray.shape
    if w <= 0:
        raise ValueError("Frame has invalid width")
    new_h = max(int(h * target_width / w), 1)
    return cv2.resize(gray, (target_width, new_h))


def is_frozen_transition(
    current_small: np.ndarray,
    previous_small: np.ndarray,
    mse_threshold: float,
) -> bool:
    """
    Return True if two pre-downscaled grayscale frames are visually identical
    within the given MSE threshold.

    Callers are responsible for downscaling via downscale_for_comparison().
    This avoids redundant downscaling when the previous frame's downscaled
    version is cached across iterations.
    """
    return compute_mse(current_small, previous_small) < mse_threshold


def compute_sharpness(gray: np.ndarray) -> float:
    """Variance of Laplacian — higher = sharper, lower = blurrier / blockier."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

REQUIRED_TOP_LEVEL_KEYS = {"black_frame", "freeze_frame", "blockiness"}


def load_config(config_path: str) -> dict:
    """Load YAML configuration and validate expected keys."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config file must contain a top-level mapping")

    missing = REQUIRED_TOP_LEVEL_KEYS - config.keys()
    if missing:
        raise ValueError(f"Missing required config section(s): {', '.join(sorted(missing))}")

    return config


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def build_report(
    video_path: str,
    fps: float,
    frame_count: int,
    black_frames: list[BlackFrameAnomaly],
    freeze_frames: list[FreezeFrameAnomaly],
    blocky_frames: list[BlockyFrameAnomaly],
) -> QAReport:
    """Assemble the final QA report from collected anomalies."""
    duration = frame_count / fps if fps > 0 else 0.0
    has_anomalies = bool(black_frames or freeze_frames or blocky_frames)

    return QAReport(
        video=Path(video_path).name,
        duration_seconds=round(duration, 1),
        total_frames=frame_count,
        anomalies={
            "black_frames": black_frames,
            "freeze_frames": freeze_frames,
            "blocky_frames": blocky_frames,
        },
        pass_=not has_anomalies,
    )


# ---------------------------------------------------------------------------
# Core detection loop
# ---------------------------------------------------------------------------

def detect_anomalies(video_path: str, config: dict) -> QAReport:
    """
    Single-pass anomaly detection.

    Returns a QAReport dataclass with all findings.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is None or fps <= 0:
            raise ValueError(
                f"Invalid or missing FPS ({fps}) for video: {video_path}. "
                "Cannot compute timestamps or durations."
            )

        # Extract thresholds from config
        black_config = config.get("black_frame", {})
        freeze_config = config.get("freeze_frame", {})
        blockiness_config = config.get("blockiness", {})

        black_threshold = black_config.get("threshold", 10.0)
        freeze_mse_threshold = freeze_config.get("mse_threshold", 2.0)
        freeze_min_duration_s = freeze_config.get("min_duration_s", 2.0)
        freeze_downscale_width = freeze_config.get("downscale_width", 256)
        blockiness_threshold = blockiness_config.get("laplacian_threshold", 50.0)

        min_freeze_transitions = int(freeze_min_duration_s * fps)

        black_frames: list[BlackFrameAnomaly] = []
        freeze_frames: list[FreezeFrameAnomaly] = []
        blocky_frames: list[BlockyFrameAnomaly] = []

        previous_small: np.ndarray | None = None
        freeze_run_start: int | None = None
        frozen_transition_count = 0

        frame_index = 0
        estimated_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        last_log_time = time.monotonic()

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            timestamp = round(frame_index / fps, 3)

            # Downscale once per frame -- reused by freeze and blockiness detectors
            small = downscale_for_comparison(gray, freeze_downscale_width)

            # --- A. Black frame detector ---
            is_black = is_black_frame(gray, black_threshold)
            if is_black:
                black_frames.append(BlackFrameAnomaly(frame=frame_index, timestamp_s=timestamp))

            # --- B. Freeze frame detector ---
            if previous_small is not None:
                if is_frozen_transition(small, previous_small, freeze_mse_threshold):
                    if freeze_run_start is None:
                        freeze_run_start = frame_index - 1
                    frozen_transition_count += 1
                else:
                    if frozen_transition_count >= min_freeze_transitions:
                        frozen_frame_count = frozen_transition_count + 1
                        freeze_frames.append(
                            FreezeFrameAnomaly(
                                start_frame=freeze_run_start,
                                end_frame=freeze_run_start + frozen_frame_count,
                                duration_s=round(frozen_frame_count / fps, 1),
                            )
                        )
                    freeze_run_start = None
                    frozen_transition_count = 0

            previous_small = small

            # --- C. Blockiness detector (skip if already black — reduces noise) ---
            #     Runs on downscaled frame (~75x faster than full resolution)
            if not is_black:
                sharpness = compute_sharpness(small)
                if sharpness < blockiness_threshold:
                    blocky_frames.append(
                        BlockyFrameAnomaly(
                            frame=frame_index,
                            timestamp_s=timestamp,
                            score=round(sharpness, 1),
                        )
                    )

            frame_index += 1

            now = time.monotonic()
            if now - last_log_time >= 2.0:
                if estimated_total > 0:
                    pct = frame_index * 100 // estimated_total
                    logger.info(
                        "Processing: %d/%d frames (%d%%)",
                        frame_index,
                        estimated_total,
                        pct,
                    )
                else:
                    logger.info("Processing: %d frames...", frame_index)
                last_log_time = now

        # Emit trailing freeze run
        if frozen_transition_count >= min_freeze_transitions:
            frozen_frame_count = frozen_transition_count + 1
            freeze_frames.append(
                FreezeFrameAnomaly(
                    start_frame=freeze_run_start,
                    end_frame=freeze_run_start + frozen_frame_count,
                    duration_s=round(frozen_frame_count / fps, 1),
                )
            )

        logger.info("Processing complete: %d frames", frame_index)
    finally:
        cap.release()

    return build_report(
        video_path=video_path,
        fps=fps,
        frame_count=frame_index,
        black_frames=black_frames,
        freeze_frames=freeze_frames,
        blocky_frames=blocky_frames,
    )


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def write_report(report: QAReport, output_path: str) -> None:
    """Write report to JSON file, creating parent directories if needed."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report.to_dict(), f, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )

    parser = argparse.ArgumentParser(
        description="Broadcast Visual QA Engine — detect video anomalies."
    )
    parser.add_argument("video_path", help="Path to the input video file")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the YAML config file. Default: config.yaml",
    )
    parser.add_argument(
        "--output",
        default="report.json",
        help="Path for the JSON report. Default: report.json",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        report = detect_anomalies(args.video_path, config)
        write_report(report, args.output)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)

    status = "PASS" if report.pass_ else "FAIL"
    print(f"QA Report written to {args.output}")
    print(f"Status: {status}")
    if not report.pass_:
        print(
            f"  Black: {len(report.anomalies.get('black_frames', []))}, "
            f"Freeze: {len(report.anomalies.get('freeze_frames', []))}, "
            f"Blocky: {len(report.anomalies.get('blocky_frames', []))}"
        )
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
