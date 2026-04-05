"""
Build the core video intelligence engine for a real-time Crowd Risk Monitoring System.

Architecture Requirements:

1. The system must process video frame-by-frame using OpenCV.
2. Use YOLOv8n (Ultralytics) for person detection only.
3. Load zone definitions from config/context.json.
4. For each zone:
    - Count number of detected persons inside zone.
    - Compute density = people_count / area_m2.
    - Track previous frame counts to compute density growth rate.
5. Implement optical flow using Farneback method.
    - Compute average motion magnitude per zone.
    - Compute direction variance (measure chaos).
6. Maintain state across frames:
    - previous_frame
    - previous_zone_counts
7. Output per frame:
    zone_features = {
        "zone_id": {
            "people_count": int,
            "density": float,
            "density_growth": float,
            "avg_velocity": float,
            "direction_variance": float
        }
    }

Constraints:
- Modular structure under /src/
- Separate files: detector.py, zones.py, motion.py, features.py
- No deep learning training.
- Must be optimized for real-time inference.
- Clean production-level Python code.
"""

import json
from typing import Dict

import numpy as np

from detector import PersonDetector
from motion import MotionAnalyzer
from zones import ZoneManager


class FrameFeatureExtractor:
    """
    Orchestrates person detection, zone management, and optical-flow analysis
    to produce a structured, zone-wise feature dictionary for every video frame.

    State maintained between frames
    --------------------------------
    - ``_prev_gray``         (inside MotionAnalyzer): previous grayscale frame
    - ``_prev_zone_density`` : per-zone density from the previous frame,
                               used to compute density_growth (per-second rate)

    Output schema per frame
    -----------------------
    .. code-block:: python

        {
            "Z1": {
                "people_count":       int,    # persons detected in zone
                "density":            float,  # people / area_m2
                "density_growth":     float,  # Δdensity × fps  (people/m²/s)
                "avg_velocity":       float,  # mean optical-flow magnitude (px/frame)
                "direction_variance": float,  # variance of flow angles (rad²)
            },
            "Z2": { ... },
        }
    """

    def __init__(
        self,
        context_path: str,
        frame_width: int,
        frame_height: int,
        model_path: str = "yolov8n.pt",
        conf: float = 0.5,
    ) -> None:
        """
        Initialise all sub-modules and per-zone state.

        Args:
            context_path:  Path to ``config/context.json``.
            frame_width:   Video frame width in pixels.
            frame_height:  Video frame height in pixels.
            model_path:    YOLOv8 weights path (auto-downloaded if absent).
            conf:          YOLO detection confidence threshold.
        """
        # Load camera config for FPS (used in density growth calculation)
        with open(context_path, "r") as fh:
            context = json.load(fh)
        fps = float(context.get("camera", {}).get("frame_rate", 25))
        self._fps: float = fps if fps > 0 else 25.0

        # Sub-modules
        self._detector = PersonDetector(model_path=model_path, conf=conf)
        self._zones = ZoneManager(context_path, frame_width, frame_height)
        self._motion = MotionAnalyzer()

        # State: previous density per zone (initialise to 0)
        self._prev_zone_density: Dict[str, float] = {
            zid: 0.0 for zid in self._zones.zone_ids
        }

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def process(self, frame: np.ndarray) -> Dict[str, Dict]:
        """
        Process a single BGR video frame and return per-zone crowd features.

        Steps
        -----
        1. Detect persons with YOLOv8n.
        2. Update Farneback optical flow with the current frame.
        3. For each zone:
           a. Count person bbox centres inside zone polygon.
           b. Compute density = people_count / area_m2.
           c. Compute density_growth = (density - prev_density) × fps.
           d. Query optical flow for avg_velocity and direction_variance.
           e. Update previous-density state.

        Args:
            frame: Current video frame in BGR format, shape (H, W, 3).

        Returns:
            zone_features dict — see class docstring for full schema.
        """
        # Step 1: person detection
        detections = self._detector.detect(frame)

        # Step 2: update optical flow state
        self._motion.update(frame)

        zone_features: Dict[str, Dict] = {}

        for zone_id in self._zones.zone_ids:
            polygon = self._zones.get_polygon(zone_id)
            area_m2 = self._zones.get_area_m2(zone_id)

            # --- Density --------------------------------------------------
            people_count = self._zones.count_persons_in_zone(zone_id, detections)
            density = people_count / area_m2 if area_m2 > 0 else 0.0

            # --- Density growth rate (people/m²/s) ------------------------
            prev_density = self._prev_zone_density[zone_id]
            density_growth = (density - prev_density) * self._fps
            self._prev_zone_density[zone_id] = density

            # --- Motion ---------------------------------------------------
            avg_velocity, direction_variance = self._motion.compute_zone_motion(polygon)

            zone_features[zone_id] = {
                "people_count":       int(people_count),
                "density":            round(density, 4),
                "density_growth":     round(density_growth, 4),
                "avg_velocity":       round(avg_velocity, 4),
                "direction_variance": round(direction_variance, 4),
            }

        return zone_features

    def reset(self) -> None:
        """
        Reset all stateful trackers.

        Call this when switching video source or after a discontinuous jump
        in the video timeline to prevent stale state contaminating results.
        """
        self._motion.reset()
        self._prev_zone_density = {zid: 0.0 for zid in self._zones.zone_ids}
