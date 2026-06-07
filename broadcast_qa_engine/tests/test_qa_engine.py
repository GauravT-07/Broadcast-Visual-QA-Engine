"""
Unit tests for the Broadcast Visual QA Engine.

Uses synthetic NumPy frames so no real video file is required.
Run from the project root with:
    PYTHONPATH=. pytest tests/test_qa_engine.py -v
"""

import cv2
import numpy as np
import pytest
import yaml

import qa_engine as qe


@pytest.fixture
def default_config(tmp_path):
    """Create a temporary config.yaml with sensible defaults."""
    config = {
        "black_frame": {"threshold": 10.0},
        "freeze_frame": {
            "mse_threshold": 10.0,
            "min_duration_s": 0.5,
            "downscale_width": 256,
        },
        "blockiness": {"laplacian_threshold": 50.0},
    }
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)
    return str(config_path)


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


# ---------------------------------------------------------------------------
# Pure detector tests (no video I/O)
# ---------------------------------------------------------------------------

class TestIsBlackFrame:
    """Boundary tests for black-frame detection."""

    def test_all_black_is_black(self):
        gray = np.zeros((100, 100), dtype=np.uint8)
        assert qe.is_black_frame(gray, threshold=10.0) is True

    def test_all_white_is_not_black(self):
        gray = np.full((100, 100), 255, dtype=np.uint8)
        assert qe.is_black_frame(gray, threshold=10.0) is False

    def test_exact_threshold_not_flagged(self):
        """Frame at exactly threshold should NOT be flagged (< not <=)."""
        gray = np.full((100, 100), 10, dtype=np.uint8)
        assert qe.is_black_frame(gray, threshold=10.0) is False

    def test_just_below_threshold_is_flagged(self):
        gray = np.full((100, 100), 9, dtype=np.uint8)
        assert qe.is_black_frame(gray, threshold=10.0) is True


class TestIsFrozenTransition:
    """Tests for freeze-frame detector logic."""

    def test_identical_frames_are_frozen(self):
        rng = np.random.RandomState(42)
        a = rng.randint(0, 255, (100, 100), dtype=np.uint8)
        b = a.copy()
        assert qe.is_frozen_transition(a, b, mse_threshold=2.0) is True

    def test_different_frames_are_not_frozen(self):
        rng = np.random.RandomState(43)
        a = rng.randint(0, 255, (100, 100), dtype=np.uint8)
        b = rng.randint(0, 255, (100, 100), dtype=np.uint8)
        assert qe.is_frozen_transition(a, b, mse_threshold=2.0) is False


class TestComputeSharpness:
    """Tests for sharpness / blockiness metric."""

    def test_black_frame_has_zero_sharpness(self):
        gray = np.zeros((100, 100), dtype=np.uint8)
        assert qe.compute_sharpness(gray) == 0.0

    def test_uniform_gray_has_zero_sharpness(self):
        gray = np.full((100, 100), 128, dtype=np.uint8)
        assert qe.compute_sharpness(gray) == 0.0

    def test_random_frame_has_high_sharpness(self):
        rng = np.random.RandomState(44)
        gray = rng.randint(0, 255, (200, 200), dtype=np.uint8)
        assert qe.compute_sharpness(gray) > 100.0

    def test_blurred_frame_has_low_sharpness(self):
        """
        Heavy Gaussian blur removes high-frequency detail and drops Laplacian
        variance — this is what our sharpness metric actually detects.
        (True macro-blocking creates sharp block edges and would register as
        *high* variance; we use blur as a proxy for compression degradation.)
        """
        rng = np.random.RandomState(45)
        h, w = 200, 200
        sharp = rng.randint(0, 255, (h, w), dtype=np.uint8)
        blurred = cv2.GaussianBlur(sharp, (51, 51), 10)
        sharpness = qe.compute_sharpness(blurred)
        assert sharpness < 50.0, f"Expected blurred frame to have low sharpness, got {sharpness}"


# ---------------------------------------------------------------------------
# End-to-end anomaly detection tests (uses synthetic video files)
# ---------------------------------------------------------------------------

class TestBlackFrameDetection:
    """Test 1: All-black frame should be flagged as black."""

    def test_black_frame_is_detected(self, tmp_path, default_config):
        config = qe.load_config(default_config)
        video_path = str(tmp_path / "black.mp4")

        frames = []
        for _ in range(5):
            frames.append(np.full((100, 100, 3), 128, dtype=np.uint8))
        frames.append(np.zeros((100, 100, 3), dtype=np.uint8))  # black
        for _ in range(4):
            frames.append(np.full((100, 100, 3), 128, dtype=np.uint8))

        make_synthetic_video(video_path, frames, fps=30.0)
        report = qe.detect_anomalies(video_path, config)

        assert len(report.anomalies["black_frames"]) == 1
        assert report.anomalies["black_frames"][0].frame == 5


class TestFreezeFrameDetection:
    """Test 2: Identical frames for > min_duration should be flagged as freeze."""

    def test_freeze_frames_are_detected(self, tmp_path, default_config):
        config = qe.load_config(default_config)
        video_path = str(tmp_path / "freeze.mp4")

        rng = np.random.RandomState(42)
        h, w = 100, 100
        frames = []
        for _ in range(5):
            frames.append(rng.randint(0, 255, (h, w, 3), dtype=np.uint8))
        frozen = rng.randint(0, 255, (h, w, 3), dtype=np.uint8)
        for _ in range(20):
            frames.append(frozen)
        for _ in range(5):
            frames.append(rng.randint(0, 255, (h, w, 3), dtype=np.uint8))

        make_synthetic_video(video_path, frames, fps=30.0)
        report = qe.detect_anomalies(video_path, config)

        freeze_list = report.anomalies["freeze_frames"]
        assert len(freeze_list) == 1
        assert freeze_list[0].duration_s >= 0.5
        # 20 frames @ 30fps = 0.667s
        assert freeze_list[0].duration_s >= 0.6

    def test_short_freeze_is_not_flagged(self, tmp_path, default_config):
        """A freeze shorter than min_duration_s should NOT be flagged."""
        config = qe.load_config(default_config)
        video_path = str(tmp_path / "short_freeze.mp4")

        rng = np.random.RandomState(123)
        frames = []
        for _ in range(5):
            frames.append(rng.randint(0, 255, (100, 100, 3), dtype=np.uint8))
        frozen = rng.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        # 10 identical frames = 0.333s < 0.5s threshold
        for _ in range(10):
            frames.append(frozen)
        for _ in range(5):
            frames.append(rng.randint(0, 255, (100, 100, 3), dtype=np.uint8))

        make_synthetic_video(video_path, frames, fps=30.0)
        report = qe.detect_anomalies(video_path, config)

        assert len(report.anomalies["freeze_frames"]) == 0


class TestBlockinessDetection:
    """Test 3: Heavily blurred frame should have low sharpness and be flagged."""

    def test_blurred_frame_is_detected(self, tmp_path, default_config):
        config = qe.load_config(default_config)
        video_path = str(tmp_path / "blurry.mp4")

        rng = np.random.RandomState(46)
        h, w = 200, 200
        frames = []
        for _ in range(10):
            frames.append(rng.randint(0, 255, (h, w, 3), dtype=np.uint8))

        # Create a heavily blurred frame (simulates compression smoothing)
        sharp = rng.randint(0, 255, (h, w, 3), dtype=np.uint8)
        blurred = cv2.GaussianBlur(sharp, (51, 51), 10)
        frames.append(blurred)

        for _ in range(10):
            frames.append(rng.randint(0, 255, (h, w, 3), dtype=np.uint8))

        make_synthetic_video(video_path, frames, fps=30.0)
        report = qe.detect_anomalies(video_path, config)

        blocky_list = report.anomalies["blocky_frames"]
        assert any(item.frame == 10 for item in blocky_list)


class TestPassFlag:
    """Ensure pass_=True only when zero anomalies are found."""

    def test_pass_when_no_anomalies(self, tmp_path, default_config):
        config = qe.load_config(default_config)
        video_path = str(tmp_path / "clean.mp4")

        rng = np.random.RandomState(47)
        frames = []
        for _ in range(30):
            frames.append(rng.randint(0, 255, (200, 200, 3), dtype=np.uint8))

        make_synthetic_video(video_path, frames, fps=30.0)
        report = qe.detect_anomalies(video_path, config)

        assert report.pass_ is True
        assert len(report.anomalies["black_frames"]) == 0
        assert len(report.anomalies["freeze_frames"]) == 0
        assert len(report.anomalies["blocky_frames"]) == 0


class TestBlackFramesNotFlaggedAsBlocky:
    """Black frames should NOT appear in blocky list (noise reduction)."""

    def test_black_frame_excluded_from_blockiness(self, tmp_path, default_config):
        config = qe.load_config(default_config)
        video_path = str(tmp_path / "black_only.mp4")

        frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(10)]
        make_synthetic_video(video_path, frames, fps=30.0)
        report = qe.detect_anomalies(video_path, config)

        assert len(report.anomalies["black_frames"]) == 10
        assert len(report.anomalies["blocky_frames"]) == 0


class TestReportSerialization:
    """Verify to_dict() produces the exact JSON schema from the assignment."""

    def test_to_dict_matches_assignment_schema(self):
        report = qe.QAReport(
            video="test.mp4",
            duration_seconds=120.4,
            total_frames=3612,
            anomalies={
                "black_frames": [qe.BlackFrameAnomaly(frame=102, timestamp_s=3.4)],
                "freeze_frames": [qe.FreezeFrameAnomaly(start_frame=200, end_frame=260, duration_s=2.0)],
                "blocky_frames": [qe.BlockyFrameAnomaly(frame=450, timestamp_s=15.0, score=12.4)],
            },
            pass_=False,
        )
        d = report.to_dict()

        # Top-level keys
        assert set(d.keys()) == {"video", "duration_seconds", "total_frames", "anomalies", "pass"}
        assert d["pass"] is False  # must be "pass", not "pass_"

        # Anomaly sub-keys
        assert set(d["anomalies"].keys()) == {"black_frames", "freeze_frames", "blocky_frames"}
        assert set(d["anomalies"]["black_frames"][0].keys()) == {"frame", "timestamp_s"}
        assert set(d["anomalies"]["freeze_frames"][0].keys()) == {"start_frame", "end_frame", "duration_s"}
        assert set(d["anomalies"]["blocky_frames"][0].keys()) == {"frame", "timestamp_s", "score"}

    def test_pass_true_when_no_anomalies(self):
        report = qe.QAReport(
            video="clean.mp4",
            duration_seconds=10.0,
            total_frames=300,
            anomalies={"black_frames": [], "freeze_frames": [], "blocky_frames": []},
            pass_=True,
        )
        d = report.to_dict()
        assert d["pass"] is True
