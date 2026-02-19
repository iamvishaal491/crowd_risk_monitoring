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

import numpy as np

# COCO dataset class index for "person"
_PERSON_CLASS_ID = 0


class PersonDetector:
    """
    Wraps YOLOv8n for real-time person detection.

    Filters YOLO outputs to return bounding boxes for the 'person' class only,
    minimising unnecessary computation in downstream modules.
    """

    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.5) -> None:
        """
        Initialise the detector.

        Args:
            model_path: Path to the YOLOv8 weights file (downloaded automatically
                        if not present).
            conf: Confidence threshold for detections (0–1).
        """
        # Lazy import — keeps the module importable even when ultralytics is
        # not installed (enables monkeypatching in unit tests).
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for real inference. "
                "Install it with:  pip install ultralytics"
            ) from exc

        self.conf = conf
        self.model = YOLO(model_path)

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """
        Run inference on a single BGR frame and return person bounding boxes.

        Args:
            frame: Current video frame in BGR format, shape (H, W, 3).

        Returns:
            detections: Float32 array of shape (N, 4) containing
                        [x1, y1, x2, y2] pixel coordinates for each
                        detected person. Returns empty (0, 4) array when
                        no persons are found.
        """
        results = self.model(frame, conf=self.conf, classes=[_PERSON_CLASS_ID], verbose=False)

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return np.empty((0, 4), dtype=np.float32)

        # Move to CPU and convert to numpy in one step
        xyxy = boxes.xyxy.cpu().numpy()  # shape (N, 4)
        return xyxy.astype(np.float32)
