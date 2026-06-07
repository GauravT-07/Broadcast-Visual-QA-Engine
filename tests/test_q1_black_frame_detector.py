"""
Unit tests for the Black Frame Detector (Q1).

Uses synthetic NumPy frames — no real video file required.
Run from the project root with:
    PYTHONPATH=. pytest tests/test_q1_black_frame_detector.py -v
"""

import cv2
import numpy as np
import pytest

import q1_black_frame_detector as q1


def make_synthetic_video(path: str, frames: list, fps: float = 30.0):
    """Write a list of BGR frames to a video file using OpenCV."""
    if not frames:
        return
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for frame in frames:
        writer.write(frame)
    writer.release()


class TestAllBlackVideoDetected:
    """A video of all-black frames should detect every frame as black."""

    def test_all_black_video_detected(self, tmp_path):
        video_path = str(tmp_path / "all_black.mp4")
        frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(10)]
        make_synthetic_video(video_path, frames, fps=30.0)

        total_frames, timestamps = q1.detect_black_frames(video_path, threshold=10.0)

        assert total_frames == 10
        assert len(timestamps) == 10
        # Timestamps at 30fps: 0.0, 0.0, 0.1, 0.1, 0.1, 0.2, ...
        expected = [round(i / 30.0, 3) for i in range(10)]
        assert timestamps == expected


class TestCleanVideoReturnsZeroBlackFrames:
    """A video with no black frames should return an empty list."""

    def test_clean_video_returns_zero_black_frames(self, tmp_path):
        video_path = str(tmp_path / "clean.mp4")
        rng = np.random.RandomState(42)
        frames = [rng.randint(40, 220, (100, 100, 3), dtype=np.uint8) for _ in range(30)]
        make_synthetic_video(video_path, frames, fps=30.0)

        total_frames, timestamps = q1.detect_black_frames(video_path, threshold=10.0)

        assert total_frames == 30
        assert len(timestamps) == 0


class TestThresholdBoundary:
    """Frames safely above the threshold should NOT be flagged."""

    def test_threshold_boundary(self, tmp_path):
        video_path = str(tmp_path / "boundary.mp4")
        # All pixels at 15 — safely above threshold = 10.0
        # (We avoid exact threshold values here because mp4v compression
        # can shift pixel values slightly; the exact < vs <= boundary is
        # verified in the pure-function tests for is_black_frame.)
        frames = [np.full((100, 100, 3), 15, dtype=np.uint8) for _ in range(5)]
        make_synthetic_video(video_path, frames, fps=30.0)

        total_frames, timestamps = q1.detect_black_frames(video_path, threshold=10.0)

        assert total_frames == 5
        assert len(timestamps) == 0


class TestInvalidVideoRaisesValueError:
    """A non-existent video path should raise ValueError."""

    def test_invalid_video_raises_valueerror(self, tmp_path):
        bad_path = str(tmp_path / "does_not_exist.mp4")

        with pytest.raises(ValueError):
            q1.detect_black_frames(bad_path)
