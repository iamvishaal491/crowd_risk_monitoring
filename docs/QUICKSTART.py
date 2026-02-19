"""
QUICK START GUIDE - Feature Engineering Module

5-minute setup to start extracting crowd features from video.
"""

print("""
╔════════════════════════════════════════════════════════════════════════════╗
║  CROWD STAMPEDE PREDICTION - FEATURE ENGINEERING MODULE                   ║
║  Quick Start Guide                                                         ║
╚════════════════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. INSTALLATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Required packages (already in context):
  ✓ ultralytics (YOLOv8) - for person detection
  ✓ opencv-python (cv2) - for optical flow
  ✓ numpy - for array operations

If missing, install:
  pip install ultralytics opencv-python numpy


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
2. PROJECT STRUCTURE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

config/
  ├── context.json                 ← Configuration (zones, gates, camera)
  ├── feature_engineering.py        ← Core module (MAIN)
  ├── integration_example.py        ← End-to-end pipeline example
  ├── test_feature_engineering.py   ← Unit tests and examples
  ├── DOCUMENTATION.py              ← Comprehensive docs
  └── QUICKSTART.py                 ← This file


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
3. VERIFY CONFIGURATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Check that context.json has:

{
  "camera": {
    "frame_rate": 25,           ← Must match your video
    "camera_id": "CAM_01"
  },
  "zones": [
    {
      "zone_id": "Z1",
      "area_m2": 300,           ← Physical area in square meters
      "safe_density": 2.5,      ← People per m² - green
      "critical_density": 4.0   ← People per m² - red
    }
  ],
  "gates": [
    {
      "gate_id": "G1",
      "zone_id": "Z1",
      "max_flow_rate_ppm": 90   ← People per minute capacity
    }
  ]
}


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
4. MINIMAL EXAMPLE (30 SECONDS)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

import cv2
import numpy as np
from ultralytics import YOLO
from feature_engineering import FrameFeatureExtractor

# 1. Load resources
model = YOLO('yolov8n.pt')
extractor = FrameFeatureExtractor('config/context.json')

# 2. Define zone boundaries (pixel coordinates)
zone_polygons = {
    'Z1': np.array([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=np.int32)
}

# 3. Process frame
frame = cv2.imread('test_image.jpg')
results = model(frame, conf=0.5)

# 4. Extract features
features = extractor.process_frame(frame, results[0], zone_polygons)

# 5. Use results
for zone_id, feat in features.items():
    print(f"Zone {zone_id}:")
    print(f"  People: {feat['people_count']}")
    print(f"  Density: {feat['density']:.2f}/m²")
    print(f"  Status: {'SAFE' if feat['density'] < 2.5 else 'ALERT'}")


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
5. PROCESS VIDEO FILE (PRODUCTION READY)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Use the integration example (most production-ready approach)
from integration_example import CrowdAnalysisPipeline
import json

# Initialize pipeline
pipeline = CrowdAnalysisPipeline(
    context_path='config/context.json',
    model_path='yolov8m.pt'  # Medium model for better accuracy
)

# Process video file
features = pipeline.process_video(
    video_path='crowd_video.mp4',
    output_path='output_annotated.mp4',  # Save with visualizations
    max_frames=500,
    confidence_threshold=0.5
)

# Print summary statistics
for frame_data in features[:10]:  # First 10 frames
    print(f"\\nFrame {frame_data['frame']}:")
    for zone_id, feat in frame_data['zones'].items():
        print(f"  {zone_id}: {feat['people_count']} people, "
              f"density={feat['density']:.2f}/m²")


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
6. REAL-TIME WEBCAM PROCESSING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

from integration_example import CrowdAnalysisPipeline

pipeline = CrowdAnalysisPipeline('config/context.json', 'yolov8n.pt')
pipeline.show_visualization = True

features = pipeline.process_webcam(max_frames=1000)

print(f"Processed {len(features)} frames")


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
7. UNDERSTANDING THE OUTPUT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Each zone returns 7 features:

Feature                          Interpretation
─────────────────────────────────────────────────────────────────────────────
people_count (int)              → Crowd size (#people)
                                  Alert if > max_safe_capacity

density (float, /m²)            → Crowding level
                                  0-2.5 = SAFE (green)
                                  2.5-4.0 = CAUTION (yellow)
                                  4.0+ = CRITICAL (red)

density_growth_rate (float, /s) → How fast crowd grows
                                  >0.5 /m²/s = rapid influx = ALERT
                                  <-0.5 /m²/s = dispersing = OK

avg_velocity (float, px/frame)  → Crowd movement speed
                                  0-1 = stationary (safe)
                                  3-5 = fast walk (alert)
                                  5+ = running (panic)

direction_variance (float)      → Movement coordination
                                  <0.3 = organized exit (safe)
                                  0.3-1.0 = mixed flow (normal)
                                  1.0+ = chaotic (PANIC INDICATOR)

opposite_flow_ratio (float)     → Bidirectional movement
                                  0.0-0.1 = unidirectional (normal)
                                  0.1-0.3 = some counter-flow (caution)
                                  0.3+ = crush/panic (ALERT)

gate_congestion_ratio (float)   → Gate overcrowding
                                  <1.0 = under capacity (safe)
                                  1.0-2.0 = approaching limit (caution)
                                  2.0+ = congestion (bottleneck risk)


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
8. ALERT LOGIC EXAMPLE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def check_alerts(features):
    for zone_id, feat in features.items():
        alerts = []
        
        # Density alerts
        if feat['density'] > 4.0:
            alerts.append(f"🔴 CRITICAL DENSITY in {zone_id}")
        elif feat['density'] > 2.5:
            alerts.append(f"🟡 HIGH DENSITY in {zone_id}")
        
        # Panic detection (combination of indicators)
        panic_score = (feat['opposite_flow_ratio'] + 
                       feat['direction_variance']/2 +
                       min(feat['density_growth_rate'], 1.0)) / 3
        
        if panic_score > 0.6:
            alerts.append(f"🔴 PANIC DETECTED in {zone_id}")
        
        # Gate congestion
        if feat['gate_congestion_ratio'] > 2.0:
            alerts.append(f"🔴 GATE CONGESTION in {zone_id}")
        
        # Rapid density increase
        if feat['density_growth_rate'] > 1.0:
            alerts.append(f"🟡 RAPID CROWD INFLUX in {zone_id}")
        
        for alert in alerts:
            print(alert)


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
9. DEFINING ZONE POLYGONS (IMPORTANT!)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Zone polygons are pixel coordinates defining the area in the camera view.

Method 1: Manual Definition
────────────────────────────
Measure pixel coordinates from your camera feed:

import numpy as np

zone_polygons = {
    'Z1': np.array([
        [100, 100],    # top-left
        [400, 100],    # top-right
        [420, 400],    # bottom-right (perspective)
        [80, 400]      # bottom-left
    ], dtype=np.int32),
    
    'Z2': np.array([
        [400, 100],
        [640, 100],
        [640, 400],
        [420, 400]
    ], dtype=np.int32)
}


Method 2: Visual Calibration Tool
──────────────────────────────────
import cv2

# Draw zones interactively on a frame
frame = cv2.imread('sample_frame.jpg')

# Click to define zone vertices, press ESC when done
# (requires implementation of interactive drawing)

# Then save the pixel coordinates


Method 3: Programmatic (Grid)
──────────────────────────────
# Divide frame into N zones

h, w = frame.shape[:2]
zone_width = w // 2
zone_height = h // 2

zones = {
    'Z1': np.array([[0, 0], [zone_width, 0], 
                    [zone_width, zone_height], [0, zone_height]], dtype=np.int32),
    'Z2': np.array([[zone_width, 0], [w, 0], 
                    [w, zone_height], [zone_width, zone_height]], dtype=np.int32)
}


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
10. COMMON ISSUES & FIXES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Problem: "FileNotFoundError: context.json not found"
─────────────────────────────────────────────────────
Solution: Make sure context.json is in the same directory as the Python script,
          or provide absolute path:
          extractor = FrameFeatureExtractor('/path/to/context.json')


Problem: "no boxes detected" or people_count always 0
──────────────────────────────────────────────────────
Solution: Lower confidence threshold or improve lighting
          results = model(frame, conf=0.3)  # Default: 0.5
          Check YOLO is detecting people: print(results[0].boxes)


Problem: Features seem wrong or inconsistent
──────────────────────────────────────────────────
Solution: Verify zone_polygons cover the correct areas
          Visualize detections and zones:
          frame_annotated = pipeline._annotate_frame(...)


Problem: Very slow processing (< 2 fps)
────────────────────────────────────────
Solution: Use smaller YOLO model (yolov8n << yolov8x)
          Lower image resolution before processing
          Remove output video saving temporarily


Problem: Optical flow is all zeros/noisy
─────────────────────────────────────────
Solution: Check for lighting changes or camera movement
          Increase optical flow window size in MotionTracker


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
11. NEXT STEPS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. ✓ Run integration_example.py to test on sample video
   python config/integration_example.py

2. ✓ Review test_feature_engineering.py for detailed examples
   python config/test_feature_engineering.py

3. ✓ Read DOCUMENTATION.py for complete API reference
   python config/DOCUMENTATION.py

4. ✓ Customize alert thresholds for your venue

5. ✓ Deploy to real-time monitoring system


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
12. SUPPORT RESOURCES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

File                             Purpose
──────────────────────────────────────────────────────────────────────────────
feature_engineering.py           → Core module (classes & functions)
integration_example.py           → Full pipeline with video/webcam support
test_feature_engineering.py      → Unit tests and usage patterns
DOCUMENTATION.py                 → Complete technical reference
QUICKSTART.py                    → This file (quick examples)

API Classes:
  - FrameFeatureExtractor        Main orchestrator
  - ZoneProcessor                 Per-zone feature computation
  - MotionTracker                 Optical flow management

Quick Functions:
  - extract_features()           Single-call feature extraction


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Happy crowd monitoring! 🎥✨

""")


# ============================================================================
# TEST THAT EVERYTHING WORKS
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("TESTING BASIC FUNCTIONALITY")
    print("="*80 + "\n")
    
    try:
        # Test imports
        print("[1/4] Checking imports...")
        import cv2
        import numpy as np
        from ultralytics import YOLO
        from feature_engineering import FrameFeatureExtractor, MotionTracker
        print("      ✓ All imports successful\n")
        
        # Test context loading
        print("[2/4] Loading context.json...")
        extractor = FrameFeatureExtractor('config/context.json')
        print(f"      ✓ Context loaded")
        print(f"      ✓ {len(extractor.zone_processors)} zones configured")
        print(f"      ✓ Frame rate: {extractor.frame_rate} fps\n")
        
        # Test motion tracker
        print("[3/4] Testing motion tracker...")
        tracker = MotionTracker()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        flow = tracker.compute_optical_flow(frame)
        print(f"      ✓ Optical flow computed")
        print(f"      ✓ Flow shape: {flow.shape}\n")
        
        # Test feature extraction (on black frame)
        print("[4/4] Testing feature extraction...")
        model = YOLO('yolov8n.pt')
        results = model(frame, conf=0.5, verbose=False)
        zone_polygons = {'Z1': np.array([[0,0],[640,0],[640,480],[0,480]], dtype=np.int32)}
        features = extractor.process_frame(frame, results[0], zone_polygons)
        print(f"      ✓ Features extracted: {list(features.keys())}")
        print(f"      ✓ Sample features: {features}\n")
        
        print("="*80)
        print("✓ ALL TESTS PASSED - Ready to process real videos!")
        print("="*80)
        
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        print("\nTroubleshooting:")
        print("1. Check context.json exists in config/")
        print("2. Run: pip install ultralytics opencv-python")
        print("3. Run: pip install torch torchvision  (for GPU support)")
