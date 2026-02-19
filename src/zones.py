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
from typing import Dict, List

import cv2
import numpy as np


class ZoneManager:
    """
    Loads zone definitions from context.json and provides:
    - Pixel-space polygons that partition the camera frame.
    - Per-zone area (m²) for density calculation.
    - Person containment counting via bbox centre point test.

    Zone polygons are generated proportionally to each zone's declared `area_m2`
    so that the zones together tile the full frame width × height.
    """

    def __init__(self, context_path: str, frame_width: int, frame_height: int) -> None:
        """
        Initialise the zone manager.

        Args:
            context_path: Path to config/context.json.
            frame_width:  Width of the video frame in pixels.
            frame_height: Height of the video frame in pixels.
        """
        with open(context_path, "r") as fh:
            context = json.load(fh)

        self._frame_width = frame_width
        self._frame_height = frame_height
        self._zones: List[dict] = context.get("zones", [])

        if not self._zones:
            raise ValueError("context.json contains no zone definitions.")

        # Validate required fields
        for z in self._zones:
            for field in ("zone_id", "area_m2"):
                if field not in z:
                    raise ValueError(f"Zone '{z.get('zone_id', '?')}' missing field '{field}'.")

        # Build pixel polygons once — split frame vertically, proportional to area_m2
        self._polygons: Dict[str, np.ndarray] = self._build_polygons()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def zone_ids(self) -> List[str]:
        """Ordered list of zone identifiers."""
        return [z["zone_id"] for z in self._zones]

    def get_polygon(self, zone_id: str) -> np.ndarray:
        """
        Return pixel-space polygon for the given zone.

        Args:
            zone_id: Zone identifier string (e.g. "Z1").

        Returns:
            Int32 array of shape (M, 2) with (x, y) vertex coordinates.

        Raises:
            KeyError: If zone_id is not found.
        """
        if zone_id not in self._polygons:
            raise KeyError(f"Zone '{zone_id}' not found.")
        return self._polygons[zone_id]

    def get_area_m2(self, zone_id: str) -> float:
        """Return the real-world area (m²) of the specified zone."""
        for z in self._zones:
            if z["zone_id"] == zone_id:
                return float(z["area_m2"])
        raise KeyError(f"Zone '{zone_id}' not found.")

    def count_persons_in_zone(self, zone_id: str, detections: np.ndarray) -> int:
        """
        Count how many detected persons fall inside the zone polygon.

        Uses the bounding-box centre point for containment — a robust
        heuristic that avoids double-counting near zone boundaries.

        Args:
            zone_id:    Zone identifier.
            detections: (N, 4) float array of [x1, y1, x2, y2] pixel coords.

        Returns:
            Number of person centres inside the zone polygon (≥ 0).
        """
        if len(detections) == 0:
            return 0

        polygon = self.get_polygon(zone_id)
        count = 0
        for bbox in detections:
            x1, y1, x2, y2 = bbox[:4]
            cx = float((x1 + x2) / 2.0)
            cy = float((y1 + y2) / 2.0)
            # pointPolygonTest: ≥ 0 means inside or on boundary
            if cv2.pointPolygonTest(polygon, (cx, cy), False) >= 0:
                count += 1
        return count

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_polygons(self) -> Dict[str, np.ndarray]:
        """
        Partition the frame into rectangular zones proportional to area_m2.

        Strategy:
        - Compute each zone's fractional share of the total area.
        - Stack zones vertically (top to bottom) so that their pixel-height
          fraction equals their area fraction.
        - This gives a simple, reproducible partition that works for any
          number of zones without requiring manual calibration.
        """
        total_area = sum(float(z["area_m2"]) for z in self._zones)
        polygons: Dict[str, np.ndarray] = {}
        y_cursor = 0

        for idx, zone in enumerate(self._zones):
            zone_id = zone["zone_id"]
            fraction = float(zone["area_m2"]) / total_area

            # Last zone gets remaining pixels to avoid rounding gaps
            if idx == len(self._zones) - 1:
                y_end = self._frame_height
            else:
                y_end = y_cursor + int(round(fraction * self._frame_height))

            polygons[zone_id] = np.array(
                [
                    [0, y_cursor],
                    [self._frame_width, y_cursor],
                    [self._frame_width, y_end],
                    [0, y_end],
                ],
                dtype=np.int32,
            )
            y_cursor = y_end

        return polygons
