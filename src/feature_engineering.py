"""
Feature Engineering Module for Real-Time CCTV-based Crowd Stampede Prediction

Computes crowd behavior features frame-by-frame:
- People count per zone
- Density and density growth rate
- Average velocity via optical flow
- Direction variance (chaotic movement indicator)
- Opposite flow percentage (panic detection)
- Gate congestion ratio
"""

import numpy as np
import cv2
import json
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict


@dataclass
class ZoneFeatures:
    """Data structure for zone-level crowd features."""
    people_count: int
    density: float
    density_growth_rate: float
    avg_velocity: float
    direction_variance: float
    opposite_flow_ratio: float
    gate_congestion_ratio: float


class MotionTracker:
    """Tracks optical flow and motion vectors between frames."""

    def __init__(self, method: str = "farneback"):
        """
        Initialize motion tracker.
        
        Args:
            method: "farneback" or "lucas_kanade"
        """
        self.method = method
        self.prev_gray = None
        self.prev_flow = None

    def compute_optical_flow(self, frame: np.ndarray) -> np.ndarray:
        """
        Compute dense optical flow using Farneback algorithm.
        
        Args:
            frame: Current video frame (BGR)
            
        Returns:
            flow: Optical flow field (2-channel array with (dx, dy) per pixel)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_flow = np.zeros((gray.shape[0], gray.shape[1], 2), dtype=np.float32)
            return self.prev_flow

        # Farneback optical flow
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            n8=True,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )

        self.prev_gray = gray
        self.prev_flow = flow
        return flow

    def reset(self):
        """Reset optical flow state."""
        self.prev_gray = None
        self.prev_flow = None


class ZoneProcessor:
    """Processes crowd features for individual zones."""

    def __init__(self, zone_config: Dict, gate_configs: List[Dict] = None):
        """
        Initialize zone processor.
        
        Args:
            zone_config: Zone configuration from context.json
            gate_configs: Associated gate configurations
        """
        self.zone_id = zone_config["zone_id"]
        self.area_m2 = zone_config["area_m2"]
        self.safe_density = zone_config["safe_density"]
        self.critical_density = zone_config["critical_density"]
        
        # Gate information if present
        self.gate_config = None
        if gate_configs:
            self.gate_config = next(
                (g for g in gate_configs if g["zone_id"] == self.zone_id),
                None
            )
        
        # Previous frame statistics for growth rate calculation
        self.prev_people_count = 0
        self.prev_density = 0.0

    def count_persons_in_zone(
        self, 
        detections: np.ndarray,
        zone_polygon: np.ndarray
    ) -> int:
        """
        Count number of persons (YOLO detections) inside zone polygon.
        
        Args:
            detections: YOLO detection results (Nx4: [x1, y1, x2, y2] in pixel coords)
            zone_polygon: Zone boundary as numpy array of vertices [[x, y], ...]
            
        Returns:
            Count of persons in zone
        """
        if len(detections) == 0:
            return 0

        count = 0
        for bbox in detections:
            x1, y1, x2, y2 = bbox[:4]
            # Use detection center point for containment check
            center = np.array([[(x1 + x2) / 2, (y1 + y2) / 2]], dtype=np.float32)
            result = cv2.pointPolygonTest(zone_polygon, center[0], False)
            if result >= 0:  # Point is inside or on boundary
                count += 1

        return count

    def compute_density(self, people_count: int) -> float:
        """
        Compute crowd density: people_count / area_m2
        
        Args:
            people_count: Number of people in zone
            
        Returns:
            Density (people per m²)
        """
        return people_count / self.area_m2 if self.area_m2 > 0 else 0.0

    def compute_density_growth_rate(
        self,
        current_density: float,
        time_interval: float = 0.04  # 1/25 fps
    ) -> float:
        """
        Compute rate of density change.
        
        Args:
            current_density: Current density
            time_interval: Time elapsed since last frame (seconds)
            
        Returns:
            Density growth rate (people/m²/s)
        """
        if time_interval <= 0:
            return 0.0
        
        growth_rate = (current_density - self.prev_density) / time_interval
        self.prev_density = current_density
        self.prev_people_count = self.people_count if hasattr(self, 'people_count') else 0
        
        return growth_rate

    def compute_motion_features(
        self,
        frame: np.ndarray,
        flow: np.ndarray,
        detections: np.ndarray,
        zone_polygon: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        Compute motion-based features using optical flow.
        
        Args:
            frame: Current video frame
            flow: Optical flow field from MotionTracker
            detections: YOLO detections in zone
            zone_polygon: Zone boundary
            
        Returns:
            Tuple of (avg_velocity, direction_variance, opposite_flow_ratio)
        """
        if flow is None or flow.shape[0] == 0:
            return 0.0, 0.0, 0.0

        # Extract motion vectors within zone
        h, w = frame.shape[:2]
        y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        
        # Get mask for pixels inside zone polygon
        zone_mask = cv2.drawContours(
            np.zeros((h, w), dtype=np.uint8),
            [zone_polygon],
            0,
            1,
            -1
        ).astype(bool)

        # Extract flow vectors in zone
        flow_in_zone = flow[zone_mask]
        
        if len(flow_in_zone) == 0:
            return 0.0, 0.0, 0.0

        # Filter out near-zero flows (noise)
        flow_magnitude = np.sqrt(flow_in_zone[:, 0]**2 + flow_in_zone[:, 1]**2)
        significant_flows = flow_in_zone[flow_magnitude > 0.5]

        if len(significant_flows) == 0:
            return 0.0, 0.0, 0.0

        # Average velocity (magnitude of flow vectors)
        avg_velocity = np.mean(np.sqrt(significant_flows[:, 0]**2 + significant_flows[:, 1]**2))

        # Direction variance
        angles = np.arctan2(significant_flows[:, 1], significant_flows[:, 0])
        direction_variance = np.var(angles)

        # Opposite flow percentage (>120° difference)
        opposite_flow_ratio = self._compute_opposite_flow_ratio(significant_flows)

        return avg_velocity, direction_variance, opposite_flow_ratio

    def _compute_opposite_flow_ratio(self, flow_vectors: np.ndarray) -> float:
        """
        Compute ratio of flow vectors moving in opposite directions.
        
        Args:
            flow_vectors: Array of motion vectors [[dx, dy], ...]
            
        Returns:
            Ratio of opposite flows (0.0 to 1.0)
        """
        if len(flow_vectors) < 2:
            return 0.0

        # Compute angles
        angles = np.arctan2(flow_vectors[:, 1], flow_vectors[:, 0])
        
        opposite_count = 0
        total_pairs = 0

        # Sample pairs to avoid O(n²) computation
        sample_size = min(len(flow_vectors), 100)
        indices = np.random.choice(len(flow_vectors), sample_size, replace=False)

        for i in range(sample_size):
            for j in range(i + 1, sample_size):
                angle_diff = abs(angles[indices[i]] - angles[indices[j]])
                # Normalize angle difference to [0, π]
                angle_diff = min(angle_diff, 2 * np.pi - angle_diff)
                
                if angle_diff >= (2 * np.pi / 3):  # >120 degrees
                    opposite_count += 1
                total_pairs += 1

        return opposite_count / total_pairs if total_pairs > 0 else 0.0

    def compute_gate_congestion_ratio(
        self,
        people_count: int,
        detection_height: float = 100  # pixels, approx person height
    ) -> float:
        """
        Compute gate congestion as ratio of people near gate to max flow rate.
        
        Args:
            people_count: Total people in zone
            detection_height: Average height of detected bounding box (pixels)
            
        Returns:
            Gate congestion ratio (0.0 to 1.0+)
        """
        if not self.gate_config or people_count == 0:
            return 0.0

        # Estimate people near gate (simple heuristic: percentage based on crowd density)
        zone_density = self.compute_density(people_count)
        critical_density = self.critical_density
        
        # Crowd pressure indicator
        pressure_ratio = zone_density / critical_density if critical_density > 0 else 0
        
        # Congestion = crowd pressure * people count / max flow rate
        max_flow_rate = self.gate_config.get("max_flow_rate_ppm", 100)
        
        # Convert max_flow_rate (people per minute) to per frame basis (25 fps)
        max_flow_per_frame = max_flow_rate / (60 * 25)
        
        congestion_ratio = min(people_count / max_flow_per_frame, 10.0) if max_flow_per_frame > 0 else 0.0
        
        return congestion_ratio

    def reset(self):
        """Reset zone statistics."""
        self.prev_people_count = 0
        self.prev_density = 0.0


class FrameFeatureExtractor:
    """Main class for extracting all crowd features from a single frame."""

    def __init__(self, context_path: str):
        """
        Initialize feature extractor.
        
        Args:
            context_path: Path to context.json configuration file
        """
        with open(context_path, 'r') as f:
            self.context = json.load(f)

        self.camera_config = self.context.get("camera", {})
        self.zones_config = self.context.get("zones", [])
        self.gates_config = self.context.get("gates", [])
        
        # Validate context
        self._validate_context()
        
        # Initialize components
        self.zone_processors: Dict[str, ZoneProcessor] = {}
        for zone_cfg in self.zones_config:
            zone_id = zone_cfg["zone_id"]
            self.zone_processors[zone_id] = ZoneProcessor(zone_cfg, self.gates_config)
        
        self.motion_tracker = MotionTracker(method="farneback")
        
        # Frame counter for time interval calculation
        self.frame_count = 0
        self.frame_rate = self.camera_config.get("frame_rate", 25)
        self.time_interval = 1.0 / self.frame_rate if self.frame_rate > 0 else 0.04

    def _validate_context(self):
        """Validate that context.json has required fields."""
        if not self.zones_config:
            raise ValueError("No zones defined in context.json")
        
        for zone in self.zones_config:
            required_fields = ["zone_id", "area_m2", "safe_density", "critical_density"]
            for field in required_fields:
                if field not in zone:
                    raise ValueError(f"Zone missing required field: {field}")

    def extract_person_detections(self, yolo_results) -> np.ndarray:
        """
        Extract person class detections from YOLO results.
        
        Args:
            yolo_results: YOLOv8 results object from model.track() or model.predict()
            
        Returns:
            Array of bounding boxes [x1, y1, x2, y2] for persons only
        """
        person_class_id = 0  # COCO class 0 is 'person'
        detections = []

        if hasattr(yolo_results, 'boxes') and yolo_results.boxes is not None:
            for box in yolo_results.boxes:
                if int(box.cls[0]) == person_class_id:
                    # Extract box coordinates
                    xyxy = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], 'cpu') else box.xyxy[0]
                    detections.append(xyxy)

        return np.array(detections) if detections else np.array([]).reshape(0, 4)

    def define_zone_polygons(self) -> Dict[str, np.ndarray]:
        """
        Define zone boundaries as polygons.
        
        NOTE: In production, these would come from calibration or config.
        Returns default rectangles for demonstration.
        
        Args:
            None
            
        Returns:
            Dictionary mapping zone_id to polygon vertices (np.ndarray)
        """
        # Placeholder: In real implementation, get from calibration/config
        # For testing, we create rectangular zones based on frame dimensions
        # This should be customized for actual camera setup
        
        zone_polygons = {}
        
        # Example: Divide frame into 2 zones
        # Adapt this based on actual camera coverage and zone boundaries
        for zone_config in self.zones_config:
            zone_id = zone_config["zone_id"]
            # Create placeholder rectangular zone (adjust based on actual layout)
            # These should be defined in configuration or via calibration tool
            zone_polygons[zone_id] = np.array(
                [[0, 0], [640, 0], [640, 360], [0, 360]],
                dtype=np.int32
            )
        
        return zone_polygons

    def process_frame(
        self,
        frame: np.ndarray,
        yolo_results,
        zone_polygons: Optional[Dict[str, np.ndarray]] = None
    ) -> Dict[str, Dict]:
        """
        Process a single frame and extract all crowd features.
        
        Args:
            frame: Video frame (BGR format)
            yolo_results: YOLOv8 detection results
            zone_polygons: Optional dict of zone boundaries; if None, uses default
            
        Returns:
            Dictionary mapping zone_id to ZoneFeatures dictionary
        """
        self.frame_count += 1
        
        # Define zones if not provided
        if zone_polygons is None:
            zone_polygons = self.define_zone_polygons()

        # Compute optical flow for motion analysis
        flow = self.motion_tracker.compute_optical_flow(frame)

        # Extract person detections
        detections = self.extract_person_detections(yolo_results)

        # Process each zone
        zone_features = {}
        
        for zone_id, processor in self.zone_processors.items():
            zone_poly = zone_polygons.get(zone_id)
            if zone_poly is None:
                continue

            # Count persons in zone
            people_count = processor.count_persons_in_zone(detections, zone_poly)
            processor.people_count = people_count

            # Density
            density = processor.compute_density(people_count)

            # Density growth rate
            density_growth_rate = processor.compute_density_growth_rate(density, self.time_interval)

            # Motion features
            avg_velocity, direction_variance, opposite_flow_ratio = processor.compute_motion_features(
                frame, flow, detections, zone_poly
            )

            # Gate congestion
            gate_congestion_ratio = processor.compute_gate_congestion_ratio(people_count)

            # Create feature object
            features = ZoneFeatures(
                people_count=people_count,
                density=round(density, 3),
                density_growth_rate=round(density_growth_rate, 4),
                avg_velocity=round(avg_velocity, 3),
                direction_variance=round(direction_variance, 4),
                opposite_flow_ratio=round(opposite_flow_ratio, 3),
                gate_congestion_ratio=round(gate_congestion_ratio, 3)
            )

            zone_features[zone_id] = asdict(features)

        return zone_features

    def reset_trackers(self):
        """Reset motion tracking and zone statistics."""
        self.motion_tracker.reset()
        for processor in self.zone_processors.values():
            processor.reset()
        self.frame_count = 0


# ============================================================================
# Convenience Functions for Quick Integration
# ============================================================================

def extract_features(
    frame: np.ndarray,
    yolo_results,
    context_path: str,
    zone_polygons: Optional[Dict[str, np.ndarray]] = None,
    extractor: Optional[FrameFeatureExtractor] = None
) -> Dict[str, Dict]:
    """
    Single-call function to extract all crowd features from a frame.
    
    Args:
        frame: Video frame (BGR format)
        yolo_results: YOLOv8 detection results
        context_path: Path to context.json
        zone_polygons: Optional custom zone polygons
        extractor: Optional pre-initialized FrameFeatureExtractor to reuse
        
    Returns:
        Dictionary of zone features
    """
    if extractor is None:
        extractor = FrameFeatureExtractor(context_path)
    
    return extractor.process_frame(frame, yolo_results, zone_polygons)


if __name__ == "__main__":
    """
    Example usage and testing.
    """
    print("Feature Engineering Module for Crowd Stampede Prediction")
    print("=" * 60)
    print("\nUsage:")
    print("  extractor = FrameFeatureExtractor('config/context.json')")
    print("  features = extractor.process_frame(frame, yolo_results, zone_polygons)")
    print("\nReturns:")
    print("  Dictionary mapping zone_id to feature dictionaries")
