"""
FEATURE ENGINEERING MODULE - COMPREHENSIVE DOCUMENTATION

A production-ready module for real-time crowd stampede prediction.
"""

# ============================================================================
# 1. ARCHITECTURE OVERVIEW
# ============================================================================

"""
The feature engineering module consists of 4 main components:

┌─────────────────────────────────────────────────────────────────┐
│           FrameFeatureExtractor (Main Orchestrator)             │
├─────────────────────────────────────────────────────────────────┤
│ - Loads context.json (zones, gates, camera config)             │
│ - Manages the pipeline for frame-by-frame processing            │
│ - Coordinates all sub-components                                │
│ - Returns structured feature dictionary                         │
└─────────────────────────────────────────────────────────────────┘
         ↓                          ↓                    ↓
    ┌─────────────┐         ┌──────────────┐     ┌─────────────┐
    │MotionTracker│         │ZoneProcessor │     │ YOLODetector│
    ├─────────────┤         │(per zone)    │     │(integrated) │
    │ Optical flow│         ├──────────────┤     ├─────────────┤
    │(Farneback)  │         │- Count       │     │Extract      │
    │             │         │- Density     │     │persons only │
    │Returns: (h, │         │- Velocity    │     │             │
    │w, 2) flow   │         │- Direction   │     │Returns: Nx4 │
    │field        │         │- Gate ratio  │     │bboxes       │
    └─────────────┘         └──────────────┘     └─────────────┘


DATAFLOW FOR SINGLE FRAME:

Input: frame (OpenCV) → YOLO results (detections) → Optical flow (motion)
         ↓
    Process each zone:
    - Count: Point-in-polygon test on detection centers
    - Density: people_count / area_m2
    - Density Growth: (density_current - density_prev) / dt
    - Velocity: Mean magnitude of flow vectors in zone
    - Direction Variance: Variance of flow vector angles
    - Opposite Flow: % of vectors differing >120°
    - Gate Congestion: people / max_flow_rate
         ↓
Output: {
    "Z1": {"people_count": 42, "density": 3.2, ...},
    "Z2": {"people_count": 28, "density": 2.1, ...}
}
"""

# ============================================================================
# 2. COMPONENT DETAILS
# ============================================================================

"""
CLASS: MotionTracker
────────────────────────────────────────────────────────────────────
PURPOSE: Compute optical flow between consecutive frames

METHODS:
  __init__(method="farneback")
    - Initialize with optical flow method
    - method: "farneback" (recommended) or "lucas_kanade"

  compute_optical_flow(frame) → np.ndarray
    - Input: Current frame (BGR, uint8)
    - Output: Flow field (h, w, 2) with (dx, dy) per pixel
    - Tracks motion between frame and previous frame
    - Returns zeros on first frame

  reset()
    - Clear previous frame data
    - Use when restarting analysis on new video

ALGORITHM: Farneback Dense Optical Flow
  - Outputs motion vector for EVERY PIXEL
  - Efficient for real-time processing
  - Captures overall crowd movement patterns
  - Stored as 2-channel array: [u, v] (horizontal & vertical flow)


CLASS: ZoneProcessor
────────────────────────────────────────────────────────────────────
PURPOSE: Compute all features for a single zone

INIT PARAMETERS:
  - zone_config: Dict with area_m2, safe_density, critical_density, zone_id
  - gate_configs: Optional list of gate configurations for congestion ratio

METHODS:
  count_persons_in_zone(detections, zone_polygon) → int
    - detections: Nx4 array [[x1,y1,x2,y2], ...] from YOLO
    - zone_polygon: Contour vertices from camera calibration
    - Uses point-in-polygon (center of detection)
    - Returns: Count of persons strictly inside zone

  compute_density(people_count) → float
    - Density = people_count / area_m2
    - Simple ratio, no smoothing
    - Returns: people per square meter

  compute_density_growth_rate(current_density, time_interval) → float
    - Growth = (density_current - density_prev) / dt
    - time_interval: Seconds since last frame (default 0.04 for 25fps)
    - Positive = increasing crowd, Negative = dispersing
    - Returns: people/m²/s

  compute_motion_features(frame, flow, detections, zone_polygon)
    → Tuple[avg_velocity, direction_variance, opposite_flow_ratio]
    
    Outputs:
      1. avg_velocity (float): Mean magnitude of flow vectors in zone
         - Pixels per frame
         - 0 = stationary, 5+ = rapid movement
      
      2. direction_variance (float): Variance of flow vector angles
         - High variance (>1.0) = chaotic movement
         - Low variance (<0.3) = coordinated movement
         - Useful for panic detection
      
      3. opposite_flow_ratio (float): % of flows >120° apart
         - 0.0 = all same direction
         - 0.5 = half going opposite
         - Panic indicator

  compute_gate_congestion_ratio(people_count) → float
    - Ratio of crowd pressure to gate capacity
    - Uses: People count, zone density, gate max_flow_rate
    - Returned value > 2.0 indicates congestion alert
    - Returns: people / max_per_second


CLASS: FrameFeatureExtractor
────────────────────────────────────────────────────────────────────
PURPOSE: Orchestrate frame processing, manage state

INIT:
  __init__(context_path: str)
    - Loads and validates context.json
    - Creates ZoneProcessor for each zone
    - Initializes MotionTracker
    - Caches camera frame_rate for time calculations

MAIN METHOD:
  process_frame(frame, yolo_results, zone_polygons=None) → Dict
    
    Returns:
    {
        "Z1": {
            "people_count": 45,
            "density": 3.2,
            "density_growth_rate": 0.15,
            "avg_velocity": 2.1,
            "direction_variance": 0.45,
            "opposite_flow_ratio": 0.12,
            "gate_congestion_ratio": 1.8
        },
        "Z2": { ... }
    }

  extract_person_detections(yolo_results) → np.ndarray
    - Filters for COCO class 0 (person) only
    - Extracts x1, y1, x2, y2 coordinates
    - Returns: Nx4 array of person bounding boxes

  define_zone_polygons(width, height) → Dict
    - Creates placeholder zone boundaries
    - Customize for your camera setup
    - Should come from camera calibration in production

  reset_trackers()
    - Clear optical flow history
    - Reset zone statistics
    - Call when starting new video


HELPER FUNCTION:
  extract_features(frame, yolo_results, context_path, 
                  zone_polygons=None, extractor=None) → Dict
    - Single-call convenience function
    - Handles extractor creation if not provided
    - Useful for quick integration
"""

# ============================================================================
# 3. FEATURE DEFINITIONS
# ============================================================================

"""
PEOPLE COUNT
─────────────────────────────────────────────────────────────────
Definition: Number of detected persons in zone
Units: Integer count
Range: 0 to ∞ (typically 0-500 for surveillance)
Calculation: Point-in-polygon test on detection centers
Use Case: Crowding assessment, trigger evacuation alerts

DENSITY
─────────────────────────────────────────────────────────────────
Definition: People per unit area
Units: people/m²
Range: 0.0 to ∞
Formula: people_count / area_m2
Safety Thresholds (from context.json):
  - green (safe): < safe_density (e.g. 2.5)
  - yellow (caution): safe_density to critical_density
  - red (critical): > critical_density (e.g. 4.0)

DENSITY GROWTH RATE
─────────────────────────────────────────────────────────────────
Definition: Rate of change in crowd density
Units: people/m²/second
Range: -∞ to +∞
Formula: (density_t - density_t-1) / Δt
Interpretation:
  - Positive = Crowd increases (potential panic trigger)
  - Large positive (>1.0) = Rapid influx (evacuation risk)
  - Negative = Crowd dispersing (recovery phase)

AVERAGE VELOCITY
─────────────────────────────────────────────────────────────────
Definition: Mean speed of crowd motion via optical flow
Units: pixels per frame
Range: 0 to max(height, width)
Calculation: Mean magnitude of flow vectors in zone
Physical Meaning:
  - 0-1: Mostly stationary (safe)
  - 1-3: Normal walking pace (acceptable)
  - 3-5: Fast movement (stress indicator)
  - 5+: Running/panic movement

DIRECTION VARIANCE
─────────────────────────────────────────────────────────────────
Definition: Variance in motion vector directions (angles)
Units: Radians² (squared variance)
Range: 0 to π²
Interpretation:
  - <0.3: Organized movement (e.g., exiting orderly)
  - 0.3-1.0: Mixed directions (normal crowd)
  - 1.0+: High variance (chaotic, panic-like behavior)

OPPOSITE FLOW RATIO
─────────────────────────────────────────────────────────────────
Definition: Percentage of motion vectors moving in opposite directions
Units: Ratio (0.0 to 1.0)
Range: 0.0 (all same direction) to 0.5 (half opposite)
Threshold: >120° angle difference considered "opposite"
Use Case: Detect counter-flows, crush situations, panic

GATE CONGESTION RATIO
─────────────────────────────────────────────────────────────────
Definition: Gate usage vs. maximum safe flow capacity
Units: Normalized ratio
Formula: (zone_people_count / estimate) / gate_max_flow_rate
Thresholds:
  - <1.0: Under capacity (safe)
  - 1.0-2.0: Approaching capacity (caution)
  - 2.0+: Over capacity (critical, congestion hazard)

If zone has no gate: Returns 0.0
"""

# ============================================================================
# 4. INTEGRATION GUIDE
# ============================================================================

"""
STEP 1: PREPARE CONTEXT FILES
──────────────────────────────────────────────────────────────────

context.json must include:
  1. Camera config (frame_rate is critical for time calculations)
  2. Zones array with: zone_id, area_m2, safe_density, critical_density
  3. Gates array (optional) with: zone_id, max_flow_rate_ppm, width_m

Example:
{
  "camera": {
    "camera_id": "CAM_01",
    "mounting_type": "fixed",
    "frame_rate": 25,
    "coverage_area_m2": 1200
  },
  "zones": [
    {
      "zone_id": "Z1",
      "area_m2": 300,
      "safe_density": 2.5,
      "critical_density": 4.0
    }
  ],
  "gates": [
    {
      "gate_id": "G1",
      "zone_id": "Z1",
      "max_flow_rate_ppm": 90
    }
  ]
}


STEP 2: INITIALIZE EXTRACTOR
──────────────────────────────────────────────────────────────────

from feature_engineering import FrameFeatureExtractor
from ultralytics import YOLO

# Create extractor (loads context.json)
extractor = FrameFeatureExtractor('config/context.json')

# Load YOLO model
model = YOLO('yolov8m.pt')  # Medium model for accuracy


STEP 3: DEFINE ZONE POLYGONS
──────────────────────────────────────────────────────────────────

# Calibration: Define zone boundaries from camera view
# Vertices should form closed polygon in pixel coordinates

import numpy as np

zone_polygons = {
    "Z1": np.array([
        [100, 150],   # top-left
        [400, 150],   # top-right
        [420, 400],   # bottom-right
        [80, 400]     # bottom-left
    ], dtype=np.int32),
    "Z2": np.array([
        [400, 150],
        [640, 150],
        [640, 400],
        [420, 400]
    ], dtype=np.int32)
}

TIP: Use your camera calibration tool or manual region selection
     to define these boundaries accurately


STEP 4: PROCESS FRAMES
──────────────────────────────────────────────────────────────────

import cv2

cap = cv2.VideoCapture('video.mp4')

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # YOLO detection
    results = model(frame, conf=0.5)
    
    # Extract all features
    features = extractor.process_frame(frame, results[0], zone_polygons)
    
    # Process results
    for zone_id, zone_feat in features.items():
        print(f"{zone_id}: {zone_feat['people_count']} people")
        
        # Check for alerts
        if zone_feat['density'] > 4.0:
            print(f"WARNING: Critical density in {zone_id}")
        
        if zone_feat['opposite_flow_ratio'] > 0.3:
            print(f"WARNING: Panic movements detected in {zone_id}")

cap.release()


STEP 5: MAINTAIN STATE
──────────────────────────────────────────────────────────────────

# Extractor maintains internal state:
# - Previous frame statistics (for growth rate)
# - Optical flow history (for motion computation)
# - Frame counter (for timing)

# Reset when switching videos or restarting:
extractor.reset_trackers()
"""

# ============================================================================
# 5. PERFORMANCE CHARACTERISTICS
# ============================================================================

"""
COMPUTATIONAL EFFICIENCY
──────────────────────────────────────────────────────────────────

Processing Time per 480p Frame (typical):
  - Optical flow computation: ~50-100ms (Farneback)
  - Zone point-in-polygon tests: ~5-10ms (10-50 detections)
  - Motion analysis: ~10-20ms
  Total: ~100-150ms per frame → 6-10 fps full pipeline

Optimization Tips:
  1. Use YOLOv8n (nano) for speed, v8m (medium) for balance
  2. Lower YOLO confidence threshold reduces detections
  3. Reduce image resolution before processing
  4. Use GPU acceleration (CUDA) for YOLO if available
  5. Batch process frames if possible

Memory Usage:
  - Optical flow: O(width * height * 2) float arrays
  - Detections: O(num_people) arrays
  - Typical: 50-100 MB per stream

Real-time Processing:
  - 30fps achievable with GPU YOLO + fast motion analysis
  - 25fps recommended for stable feature extraction


ACCURACY CONSIDERATIONS
──────────────────────────────────────────────────────────────────

Person Count Accuracy:
  - Depends on YOLO detection quality
  - Occlusion/overlap in dense crowds: ±10-15% error
  - Mitigation: Use tracking instead of detection

Density Calculation:
  - Only accurate if area_m2 is correctly calibrated
  - Camera angle affects perceived zone area
  - Recommend camera calibration tool before deployment

Optical Flow Issues:
  - Farneback may fail with very dense crowds (>10 people/m²)
  - Lucas-Kanade slower but more stable for extreme conditions
  - Consider hybrid approach for extreme crowding

Motion Vector Interpretation:
  - Optical flow magnitude depends on camera resolution
  - Normalize by pixels-per-meter for physical interpretation
  - Can be misleading with camera movement (use stabilization)
"""

# ============================================================================
# 6. TROUBLESHOOTING
# ============================================================================

"""
PROBLEM: Features always zero or very small
──────────────────────────────────────────────────────────────────
Causes:
  1. Zone polygons defined incorrectly
  2. YOLO detections not finding people
  3. Very few objects in frame

Solutions:
  - Verify zone_polygons cover actual zones
  - Check YOLO confidence threshold (try 0.3)
  - Print detection count: len(detections)
  - Visualize zones and detections on frame


PROBLEM: Inconsistent or jumpy features between frames
──────────────────────────────────────────────────────────────────
Causes:
  1. YOLO detections unstable (flickering)
  2. Optical flow noisy in low-light conditions
  3. Time interval calculation wrong

Solutions:
  - Add temporal smoothing (moving average over 5 frames)
  - Use YOLO tracking instead of detection
  - Improve lighting or camera settings
  - Verify frame_rate in context.json matches actual


PROBLEM: Density growth rate unrealistic
──────────────────────────────────────────────────────────────────
Causes:
  1. People count jumping due to detection instability
  2. Wrong time_interval calculation
  3. Zone too small (high relative changes)

Solutions:
  - Implement Kalman filter on people_count
  - Increase zone area_m2 if possible
  - Add smoothing: growth_rate = α*current + (1-α)*prev


PROBLEM: Opposite flow always 0 or always high
──────────────────────────────────────────────────────────────────
Causes:
  1. Few motion vectors (stationary crowd)
  2. Optical flow threshold too high
  3. Noisy motion from camera movement

Solutions:
  - Lower significant_flow threshold (currently 0.5)
  - Stabilize camera or use digital stabilization
  - Sample fewer flow vectors (high overhead for large zones)


PROBLEM: Gate congestion ratio not meaningful
──────────────────────────────────────────────────────────────────
Causes:
  1. max_flow_rate_ppm not realistic
  2. People count estimation poor
  3. Gate not properly configured in context.json

Solutions:
  - Calibrate max_flow_rate from real observations
  - Use tracking for accurate people count
  - Verify gate is associated with zone (check zone_id)
  - Consider people distribution near gate (current: heuristic)
"""

# ============================================================================
# 7. ADVANCED USAGE
# ============================================================================

"""
CUSTOM MOTION ANALYSIS
──────────────────────────────────────────────────────────────────

# Use optical flow directly for custom analysis
tracker = MotionTracker()
frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
flow = tracker.compute_optical_flow(frame)

# Extract specific statistics
u = flow[:,:,0]  # Horizontal component
v = flow[:,:,1]  # Vertical component
magnitude = np.sqrt(u**2 + v**2)
direction = np.arctan2(v, u)

# Custom metrics
horizontal_motion = np.mean(np.abs(u))
vertical_motion = np.mean(np.abs(v))
rotation = np.std(direction)


MULTI-ZONE ANALYSIS
──────────────────────────────────────────────────────────────────

# Analyze relationships between zones
features = extractor.process_frame(frame, results[0], zone_polygons)

z1_density = features['Z1']['density']
z2_density = features['Z2']['density']

density_delta = z1_density - z2_density
if density_delta > 1.0:
    print("Crowd migrating from Z1 to Z2")

# Flow direction between zones
z1_velocity = features['Z1']['avg_velocity']
z2_velocity = features['Z2']['avg_velocity']
if z1_velocity > z2_velocity:
    print("Faster exit from Z1")


PANIC DETECTION ENSEMBLE
──────────────────────────────────────────────────────────────────

def detect_panic(features, zone_id):
    zone_feat = features[zone_id]
    
    panic_score = 0.0
    
    # High opposite flow = 40% weight
    opposite_flow = zone_feat['opposite_flow_ratio']
    panic_score += opposite_flow * 0.40
    
    # High direction variance = 30% weight
    direction_var = min(zone_feat['direction_variance'] / 2.0, 1.0)
    panic_score += direction_var * 0.30
    
    # Rapid density increase = 20% weight
    growth_rate = min(zone_feat['density_growth_rate'] / 2.0, 1.0)
    panic_score += max(growth_rate, 0.0) * 0.20
    
    # High velocity = 10% weight
    velocity = min(zone_feat['avg_velocity'] / 10.0, 1.0)
    panic_score += velocity * 0.10
    
    return panic_score  # 0.0 = safe, 1.0 = severe panic


TEMPORAL SMOOTHING
──────────────────────────────────────────────────────────────────

from collections import deque

class SmoothedFeatures:
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.buffers = {}  # zone_id -> deque of feature dicts
    
    def update(self, features):
        smoothed = {}
        for zone_id, feat in features.items():
            if zone_id not in self.buffers:
                self.buffers[zone_id] = deque(maxlen=self.window_size)
            
            self.buffers[zone_id].append(feat)
            
            # Average over window
            smoothed[zone_id] = {
                'people_count': round(np.mean([f['people_count'] for f in self.buffers[zone_id]])),
                'density': np.mean([f['density'] for f in self.buffers[zone_id]]),
                'avg_velocity': np.mean([f['avg_velocity'] for f in self.buffers[zone_id]]),
                # ... other fields
            }
        
        return smoothed
"""

# ============================================================================
# 8. PRODUCTION DEPLOYMENT CHECKLIST
# ============================================================================

"""
PRE-DEPLOYMENT
  ☐ Camera calibration complete (area_m2 accurate)
  ☐ Zone polygons defined in calibration tool
  ☐ context.json with all zones and gates
  ☐ YOLO model selected and tested
  ☐ Frame rate verified and set correctly
  ☐ Output schema validated (test with sample video)
  ☐ Performance benchmarked on target hardware
  ☐ Error handling for dropped frames implemented
  ☐ Logging/monitoring setup complete
  ☐ Alert thresholds calibrated for your venue

DURING OPERATION
  ☐ Monitor CPU/GPU utilization
  ☐ Check for dropped frames
  ☐ Validate features are within expected ranges
  ☐ Review false positive/negative rate
  ☐ Collect ground truth labels for validation
  ☐ Monitor optical flow quality (test with static scenes)

MAINTENANCE
  ☐ Retrain YOLO if detection quality degrades
  ☐ Recalibrate zones if camera moves
  ☐ Update density thresholds based on actual incidents
  ☐ Profile code periodically for optimization
  ☐ Backup feature logs for analysis
  ☐ Version control all configurations
"""

print(__doc__)
