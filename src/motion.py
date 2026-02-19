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

from typing import Optional, Tuple

import cv2
import numpy as np


# Minimum flow magnitude (px/frame) to be treated as real motion (not noise)
_MOTION_THRESHOLD = 0.5


class MotionAnalyzer:
    """
    Dense optical flow engine using Gunnar Farneback's polynomial expansion method.

    Maintains a single-frame state (previous grayscale frame + computed flow)
    and exposes per-zone statistics:
    - avg_velocity      — average movement speed (px/frame)
    - direction_variance — spread of movement angles (radians²); high = chaos
    """

    def __init__(self) -> None:
        """Initialise with no prior frame (cold start)."""
        self._prev_gray: Optional[np.ndarray] = None
        self._flow: Optional[np.ndarray] = None  # shape (H, W, 2)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def update(self, frame: np.ndarray) -> None:
        """
        Ingest a new BGR frame, compute dense optical flow from the previous
        frame to this one, and store the result for zone queries.

        On the very first call (no previous frame) the internal flow is set
        to zeros — zone statistics will therefore be 0.0 for frame 1, which
        is the correct behaviour.

        Args:
            frame: Current BGR video frame, shape (H, W, 3).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None:
            # Cold start: store first frame, initialise zero flow
            self._prev_gray = gray
            self._flow = np.zeros((*gray.shape, 2), dtype=np.float32)
            return

        self._flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray,
            gray,
            flow=None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        self._prev_gray = gray

    def compute_zone_motion(
        self, zone_polygon: np.ndarray
    ) -> Tuple[float, float]:
        """
        Compute motion statistics for pixels inside the given zone polygon.

        Args:
            zone_polygon: Int32 array of shape (M, 2) with zone vertices.

        Returns:
            avg_velocity       (float): Mean magnitude of significant flow vectors
                                        (pixels per frame). 0.0 if no motion.
            direction_variance (float): Variance of flow-vector angles in radians².
                                        High values indicate chaotic, multi-directional
                                        movement. 0.0 if no significant motion.
        """
        if self._flow is None:
            return 0.0, 0.0

        h, w = self._flow.shape[:2]

        # Build a binary mask for the zone polygon
        zone_mask = cv2.drawContours(
            np.zeros((h, w), dtype=np.uint8),
            [zone_polygon],
            contourIdx=0,
            color=1,
            thickness=-1,  # filled
        ).astype(bool)

        # Extract flow vectors inside zone
        flow_in_zone = self._flow[zone_mask]  # shape (K, 2) where K = zone pixels

        if len(flow_in_zone) == 0:
            return 0.0, 0.0

        # Compute per-pixel magnitudes
        magnitudes = np.hypot(flow_in_zone[:, 0], flow_in_zone[:, 1])

        # Keep only vectors above the noise threshold
        significant = magnitudes >= _MOTION_THRESHOLD
        if not np.any(significant):
            return 0.0, 0.0

        sig_vectors = flow_in_zone[significant]
        sig_magnitudes = magnitudes[significant]

        avg_velocity = float(np.mean(sig_magnitudes))

        # Angle of each significant flow vector (radians, range [-π, π])
        angles = np.arctan2(sig_vectors[:, 1], sig_vectors[:, 0])
        direction_variance = float(np.var(angles))

        return avg_velocity, direction_variance

    def reset(self) -> None:
        """Clear internal state — call when switching video source."""
        self._prev_gray = None
        self._flow = None
