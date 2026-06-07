#!/usr/bin/env python3
"""
Black Frame Detector

Detects black frames in a video file using OpenCV.
A frame is considered black if its average pixel intensity falls below a threshold.

Usage:
    python q1_black_frame_detector.py <video_path> [--threshold 10]

Exit codes:
    0 - No black frames detected
    1 - One or more black frames detected
    2 - Input error (file not found, unreadable, invalid FPS)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import cv2
import numpy as np


logger = logging.getLogger(__name__)


def is_black_frame(gray: np.ndarray, threshold: float) -> bool:
    """Return True if the grayscale frame's mean pixel value is below threshold."""
    return cv2.mean(gray)[0] < threshold


def detect_black_frames(video_path: str, threshold: float = 10.0) -> tuple[int, list[float]]:
    """
    Process a video frame-by-frame and detect black frames.

    Args:
        video_path: Path to the input video file.
        threshold: Mean intensity threshold (0-255). Frames below this are black.

    Returns:
        Tuple of (total_frames, black_timestamps)

    Raises:
        ValueError: If the video cannot be opened or has an invalid FPS.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is None or fps <= 0:
            raise ValueError(f"Invalid or missing FPS ({fps}) for video: {video_path}")

        black_timestamps: list[float] = []
        frame_index = 0
        estimated_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        last_log_time = time.monotonic()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if is_black_frame(gray, threshold):
                timestamp = round(frame_index / fps, 3)
                black_timestamps.append(timestamp)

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

        logger.info("Processing complete: %d frames", frame_index)
    finally:
        cap.release()

    return frame_index, black_timestamps


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )

    parser = argparse.ArgumentParser(
        description="Detect black frames in a video file."
    )
    parser.add_argument("video_path", help="Path to the input video file")
    parser.add_argument(
        "--threshold",
        type=float,
        default=10.0,
        help="Mean intensity threshold (0-255). Default: 10",
    )
    args = parser.parse_args()

    try:
        total_frames, black_timestamps = detect_black_frames(
            args.video_path, args.threshold
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)

    print(f"Total frames: {total_frames}")
    print(f"Black frames detected: {len(black_timestamps)}")
    if black_timestamps:
        ts_str = ", ".join(f"{t:.3f}s" for t in black_timestamps)
        print(f"Timestamps: {ts_str}")
        print("Exit code: 1")
        sys.exit(1)
    else:
        print("Exit code: 0")
        sys.exit(0)


if __name__ == "__main__":
    main()
