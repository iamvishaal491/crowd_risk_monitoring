"""
Tests for Core Video Intelligence Engine — Segment 1.

All tests use synthetic frames. The PersonDetector tests inject a fake
ultralytics module via sys.modules so no real YOLO download is required.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Path setup — allow importing from src/
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

CONFIG_PATH = str(Path(__file__).parent.parent / "config" / "context.json")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_frame(h: int = 480, w: int = 640, color=(50, 50, 50)) -> np.ndarray:
    """Return a solid-colour BGR frame."""
    return np.full((h, w, 3), fill_value=color, dtype=np.uint8)


def _moving_frame(h: int = 480, w: int = 640, shift: int = 0) -> np.ndarray:
    """Frame with a white rectangle at a shifted position — creates real optical flow."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    x = 100 + shift
    frame[100:200, x: x + 100] = 255
    return frame


def _install_fake_ultralytics():
    """Inject a minimal ultralytics stub into sys.modules and return the fake YOLO class."""
    fake_xyxy = np.array([[10.0, 20.0, 50.0, 80.0],
                           [60.0, 30.0, 90.0, 100.0]], dtype=np.float32)

    fake_boxes = MagicMock()
    fake_boxes.__len__ = MagicMock(return_value=2)
    fake_boxes.xyxy.cpu.return_value.numpy.return_value = fake_xyxy

    fake_result = MagicMock()
    fake_result.boxes = fake_boxes

    fake_model_callable = MagicMock(return_value=[fake_result])

    fake_ultralytics = MagicMock()
    fake_ultralytics.YOLO.return_value = fake_model_callable
    sys.modules["ultralytics"] = fake_ultralytics

    return fake_model_callable


# ---------------------------------------------------------------------------
# 1. PersonDetector: returns correct shape, dtype
# ---------------------------------------------------------------------------

class TestPersonDetector:
    def test_detect_returns_correct_shape(self):
        """
        PersonDetector.detect() must return an (N, 4) float32 ndarray.
        A fake ultralytics module is injected so no real YOLO is needed.
        """
        import importlib

        fake_model = _install_fake_ultralytics()

        # Force fresh import of detector so it picks up the fake module
        sys.modules.pop("detector", None)
        import detector as det_mod

        d = det_mod.PersonDetector(model_path="yolov8n.pt", conf=0.5)
        d.model = fake_model  # override with fake callable

        result = d.detect(_make_frame())

        assert result.ndim == 2,         "detect() must return a 2D array"
        assert result.shape[1] == 4,     "detect() must return (N, 4) bounding boxes"
        assert result.dtype == np.float32, "detect() must return float32"


# ---------------------------------------------------------------------------
# 2. ZoneManager: containment counting
# ---------------------------------------------------------------------------

class TestZoneManager:
    def test_person_counting_in_zones(self):
        """Persons are counted based on bbox centre falling inside zone polygon."""
        from zones import ZoneManager

        zm = ZoneManager(CONFIG_PATH, frame_width=640, frame_height=480)

        # Z1 has area=300, Z2 has area=600, total=900.
        # Vertical split: Z1 = top 160px  (300/900 * 480 ≈ 160), Z2 = rest
        det_in_z1 = np.array([[100.0, 20.0, 140.0,  80.0]])  # centre y = 50  → Z1
        det_in_z2 = np.array([[100.0, 280.0, 140.0, 320.0]]) # centre y = 300 → Z2

        all_dets = np.vstack([det_in_z1, det_in_z2])

        count_z1 = zm.count_persons_in_zone("Z1", all_dets)
        count_z2 = zm.count_persons_in_zone("Z2", all_dets)

        assert count_z1 == 1, f"Z1 expected 1 person, got {count_z1}"
        assert count_z2 == 1, f"Z2 expected 1 person, got {count_z2}"

    def test_empty_detections_returns_zero(self):
        from zones import ZoneManager
        zm = ZoneManager(CONFIG_PATH, 640, 480)
        assert zm.count_persons_in_zone("Z1", np.empty((0, 4))) == 0

    def test_area_m2_loaded_correctly(self):
        from zones import ZoneManager
        zm = ZoneManager(CONFIG_PATH, 640, 480)
        assert zm.get_area_m2("Z1") == 300.0
        assert zm.get_area_m2("Z2") == 600.0


# ---------------------------------------------------------------------------
# 3. MotionAnalyzer: cold-start → zero; second frame → non-zero
# ---------------------------------------------------------------------------

class TestMotionAnalyzer:
    def test_first_frame_zero_velocity(self):
        """On the very first frame (no prior state) velocity must be 0.0."""
        from motion import MotionAnalyzer
        from zones import ZoneManager

        zm = ZoneManager(CONFIG_PATH, 640, 480)
        an = MotionAnalyzer()

        an.update(_make_frame())

        polygon = zm.get_polygon("Z1")
        vel, var = an.compute_zone_motion(polygon)

        assert vel == 0.0
        assert var == 0.0

    def test_moving_frame_nonzero_velocity(self):
        """After two different frames, motion statistics must be > 0."""
        from motion import MotionAnalyzer

        an = MotionAnalyzer()
        an.update(_moving_frame(shift=0))
        an.update(_moving_frame(shift=30))  # 30-pixel shift creates significant flow

        # Full-frame polygon to maximise captured motion
        poly = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=np.int32)
        vel, _ = an.compute_zone_motion(poly)

        assert vel > 0.0, f"Expected non-zero velocity after motion, got {vel}"

    def test_reset_clears_state(self):
        """After reset(), the next frame is treated as a cold start → velocity = 0."""
        from motion import MotionAnalyzer

        an = MotionAnalyzer()
        an.update(_make_frame())
        an.reset()
        an.update(_make_frame())

        poly = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=np.int32)
        vel, _ = an.compute_zone_motion(poly)

        assert vel == 0.0


# ---------------------------------------------------------------------------
# 4. FrameFeatureExtractor: output schema validation
# ---------------------------------------------------------------------------

class TestFrameFeatureExtractor:
    def _get_extractor(self):
        """Return a FrameFeatureExtractor with PersonDetector.detect mocked out."""
        _install_fake_ultralytics()

        # Make detector return zero detections
        sys.modules.pop("detector", None)
        import detector as det_mod
        det_mod.PersonDetector.detect = lambda self, frame: np.empty((0, 4), dtype=np.float32)
        det_mod.PersonDetector.__init__ = lambda *a, **kw: None

        sys.modules.pop("features", None)
        import features as feat_mod

        ext = feat_mod.FrameFeatureExtractor.__new__(feat_mod.FrameFeatureExtractor)

        import json
        from motion import MotionAnalyzer
        from zones import ZoneManager

        with open(CONFIG_PATH) as fh:
            ctx = json.load(fh)
        ext._fps = float(ctx.get("camera", {}).get("frame_rate", 25))
        ext._zones = ZoneManager(CONFIG_PATH, 640, 480)
        ext._motion = MotionAnalyzer()
        ext._detector = det_mod.PersonDetector.__new__(det_mod.PersonDetector)
        ext._prev_zone_density = {zid: 0.0 for zid in ext._zones.zone_ids}

        return ext

    def test_output_schema(self):
        """
        After two frames the output must contain both zones and all
        five required keys with the correct Python types.
        """
        ext = self._get_extractor()

        ext.process(_make_frame(color=(30, 30, 30)))
        result = ext.process(_make_frame(color=(80, 80, 80)))

        assert "Z1" in result
        assert "Z2" in result

        required = {"people_count", "density", "density_growth", "avg_velocity", "direction_variance"}

        for zone_id, feat in result.items():
            assert set(feat.keys()) == required, (
                f"Zone {zone_id} missing keys: {required - set(feat.keys())}"
            )
            assert isinstance(feat["people_count"],       int),   "people_count must be int"
            assert isinstance(feat["density"],            float), "density must be float"
            assert isinstance(feat["density_growth"],     float), "density_growth must be float"
            assert isinstance(feat["avg_velocity"],       float), "avg_velocity must be float"
            assert isinstance(feat["direction_variance"], float), "direction_variance must be float"

    def test_density_growth_zero_on_first_frame(self):
        """density_growth must be 0.0 on the first frame (no previous state)."""
        ext = self._get_extractor()
        result = ext.process(_make_frame())

        for zone_id, feat in result.items():
            assert feat["density_growth"] == 0.0, (
                f"Expected density_growth=0.0 on first frame for {zone_id}, got {feat['density_growth']}"
            )


# ---------------------------------------------------------------------------
# End of tests
# ---------------------------------------------------------------------------
