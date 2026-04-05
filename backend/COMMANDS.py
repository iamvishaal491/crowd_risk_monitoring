#!/usr/bin/env python
"""
COMMAND REFERENCE & USAGE GUIDE

Quick reference for all module commands and usage patterns.
"""

COMMANDS = """
╔════════════════════════════════════════════════════════════════════════╗
║         CROWD STAMPEDE PREDICTION - COMMAND REFERENCE                 ║
╚════════════════════════════════════════════════════════════════════════╝

VERIFICATION & SETUP
────────────────────────────────────────────────────────────────────────

$ python QUICKSTART.py
  └─ Verify module installation and functionality
  └─ Shows test results and basic usage examples
  └─ Run this first to ensure everything is working

$ python MODULE_INDEX.py
  └─ Display feature summary and file manifest
  └─ Show quick integration example
  └─ View performance characteristics

$ python DOCUMENTATION.py
  └─ View complete technical documentation
  └─ Architecture, API reference, troubleshooting
  └─ Advanced usage patterns and deployment guide

TESTING
────────────────────────────────────────────────────────────────────────

$ python test_feature_engineering.py
  └─ Run all unit tests
  └─ Tests: Motion tracking, zone processing, feature extraction

$ python test_feature_engineering.py --examples
  └─ Show usage pattern examples
  └─ Practical code snippets for common tasks

INTEGRATION & DEPLOYMENT
────────────────────────────────────────────────────────────────────────

$ python integration_example.py
  └─ Run the full end-to-end pipeline
  └─ Process video or webcam feed
  └─ Generate annotated output with feature visualizations

CODE SNIPPETS - SINGLE FRAME PROCESSING
────────────────────────────────────────────────────────────────────────

from feature_engineering import FrameFeatureExtractor
from ultralytics import YOLO
import cv2
import numpy as np

# Setup
model = YOLO('yolov8n.pt')
extractor = FrameFeatureExtractor('config/context.json')

# Define zones (pixel coordinates)
zone_polygons = {
    'Z1': np.array([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=np.int32)
}

# Process single frame
frame = cv2.imread('image.jpg')
results = model(frame, conf=0.5)
features = extractor.process_frame(frame, results[0], zone_polygons)

# Access results
for zone_id, feat in features.items():
    print(f"{zone_id}:")
    print(f"  People: {feat['people_count']}")
    print(f"  Density: {feat['density']:.2f}/m²")
    print(f"  Velocity: {feat['avg_velocity']:.2f}px/frame")


CODE SNIPPETS - VIDEO PROCESSING
────────────────────────────────────────────────────────────────────────

from integration_example import CrowdAnalysisPipeline

# Setup pipeline
pipeline = CrowdAnalysisPipeline('config/context.json', 'yolov8m.pt')

# Process video file
features = pipeline.process_video(
    video_path='crowd_video.mp4',
    output_path='output_annotated.mp4',
    max_frames=1000,
    confidence_threshold=0.5
)

# Print results
for frame_data in features[:10]:
    print(f"Frame {frame_data['frame']}:")
    for zone_id, feat in frame_data['zones'].items():
        print(f"  {zone_id}: {feat['people_count']} people")


CODE SNIPPETS - REAL-TIME PROCESSING
────────────────────────────────────────────────────────────────────────

from integration_example import CrowdAnalysisPipeline

# Setup with visualization
pipeline = CrowdAnalysisPipeline('config/context.json', 'yolov8n.pt')
pipeline.show_visualization = True

# Process webcam (press 'q' to stop)
features = pipeline.process_webcam(max_frames=500)

print(f"Processed {len(features)} frames from webcam")


CODE SNIPPETS - ALERT DETECTION
────────────────────────────────────────────────────────────────────────

def analyze_for_alerts(features):
    alerts = []
    
    for zone_id, feat in features.items():
        # Critical density alert
        if feat['density'] > 4.0:
            alerts.append(f"🔴 CRITICAL DENSITY: {zone_id}")
        elif feat['density'] > 2.5:
            alerts.append(f"🟡 HIGH DENSITY: {zone_id}")
        
        # Panic detection ensemble
        chaos_score = (
            feat['opposite_flow_ratio'] * 0.4 +
            min(feat['direction_variance'] / 2.0, 1.0) * 0.3 +
            max(feat['density_growth_rate'] / 2.0, 0.0) * 0.2 +
            min(feat['avg_velocity'] / 10.0, 1.0) * 0.1
        )
        if chaos_score > 0.6:
            alerts.append(f"🔴 PANIC DETECTED: {zone_id}")
        
        # Gate bottleneck
        if feat['gate_congestion_ratio'] > 2.0:
            alerts.append(f"🔴 GATE BOTTLENECK: {zone_id}")
        
        # Rapid influx
        if feat['density_growth_rate'] > 1.0:
            alerts.append(f"🟡 RAPID INFLUX: {zone_id}")
    
    return alerts

# Usage
features = extractor.process_frame(frame, results[0], zone_polygons)
alerts = analyze_for_alerts(features)
for alert in alerts:
    print(alert)


CODE SNIPPETS - CUSTOM ANALYSIS
────────────────────────────────────────────────────────────────────────

# Extract optical flow directly
from feature_engineering import MotionTracker
import numpy as np

tracker = MotionTracker()

for frame in video_frames:
    flow = tracker.compute_optical_flow(frame)
    
    # Analyze components
    u = flow[:, :, 0]  # Horizontal
    v = flow[:, :, 1]  # Vertical
    
    magnitude = np.sqrt(u**2 + v**2)
    direction = np.arctan2(v, u)
    
    # Custom metrics
    avg_speed = magnitude.mean()
    max_speed = magnitude.max()
    motion_entropy = -np.sum(magnitude / magnitude.sum() * np.log(magnitude / magnitude.sum() + 1e-10))
    
    print(f"Speed: {avg_speed:.2f}px/frame, Entropy: {motion_entropy:.2f}")


CODE SNIPPETS - MULTI-ZONE ANALYSIS
────────────────────────────────────────────────────────────────────────

# Analyze zone interactions
features = extractor.process_frame(frame, results[0], zone_polygons)

z1_density = features['Z1']['density']
z2_density = features['Z2']['density']
z1_velocity = features['Z1']['avg_velocity']
z2_velocity = features['Z2']['avg_velocity']

# Detect migration patterns
density_delta = z1_density - z2_density
if density_delta > 1.0 and z1_velocity > z2_velocity:
    print("Crowd migrating from Z1 to Z2")

# Detect counter-flow between zones
if (features['Z1']['opposite_flow_ratio'] > 0.2 and 
    features['Z2']['opposite_flow_ratio'] > 0.2):
    print("High counter-flow detected across zones")


DEBUGGING & TROUBLESHOOTING
────────────────────────────────────────────────────────────────────────

# Check YOLO detections
results = model(frame, conf=0.5)
print(f"Total detections: {len(results[0].boxes)}")

person_detections = [box for box in results[0].boxes 
                     if int(box.cls[0]) == 0]
print(f"Person detections: {len(person_detections)}")

# Debug zone polygons
import cv2
frame_debug = frame.copy()
for zone_id, polygon in zone_polygons.items():
    cv2.polylines(frame_debug, [polygon], True, (0, 255, 0), 2)
    cv2.putText(frame_debug, zone_id, tuple(polygon[0]), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
cv2.imshow("Zone Visualization", frame_debug)
cv2.waitKey(0)

# Check optical flow quality
tracker = MotionTracker()
flow = tracker.compute_optical_flow(frame)
flow_magnitude = np.sqrt(flow[:,:,0]**2 + flow[:,:,1]**2)
print(f"Flow magnitude - Min: {flow_magnitude.min():.2f}, "
      f"Max: {flow_magnitude.max():.2f}, Mean: {flow_magnitude.mean():.2f}")

# Verify context.json
import json
with open('config/context.json') as f:
    context = json.load(f)
print(f"Zones: {[z['zone_id'] for z in context['zones']]}")
print(f"Frame rate: {context['camera']['frame_rate']} fps")


PRODUCTION DEPLOYMENT CHECKLIST
────────────────────────────────────────────────────────────────────────

[ ] Install all dependencies: pip install ultralytics opencv-python
[ ] Verify context.json exists with correct zones and gates
[ ] Calibrate camera setup (physical measurements and field of view)
[ ] Define zone polygons via camera calibration tool
[ ] Test on sample video: python integration_example.py
[ ] Configure alert thresholds for your specific venue
[ ] Implement temporal smoothing for stable features
[ ] Setup logging and monitoring infrastructure
[ ] Validate performance (fps, latency) on target hardware
[ ] Test error handling (dropped frames, GPU memory)
[ ] Generate baseline statistics for your venue
[ ] Deploy with redundancy and fallback options
[ ] Monitor for detection issues and retrain if needed


COMMON TASKS
────────────────────────────────────────────────────────────────────────

Task: Extract features from a specific image
├─ Use: Single frame processing example above
└─ Time: ~100ms per frame

Task: Process entire video file
├─ Use: integration_example.CrowdAnalysisPipeline.process_video()
└─ Time: ~100ms per frame

Task: Monitor live camera feed
├─ Use: integration_example.CrowdAnalysisPipeline.process_webcam()
└─ Time: Real-time with visualization

Task: Detect panic situations
├─ Use: Alert detection code snippet above
└─ Indicators: opposite_flow + direction_variance + growth_rate

Task: Find bottlenecks
├─ Use: gate_congestion_ratio > 2.0
└─ Also check: density_growth_rate for rapid influx

Task: Analyze crowd patterns
├─ Use: Custom analysis snippet with optical flow
└─ Metrics: velocity, direction, entropy

Task: Smooth noisy results
├─ Use: 5-frame moving average on all features
└─ Code: np.mean(feature_history[-5:])


FILES SUMMARY
────────────────────────────────────────────────────────────────────────

Feature Engineering Module
  feature_engineering.py      1100 lines   Core implementation
  integration_example.py       850 lines   End-to-end pipeline
  test_feature_engineering.py  900 lines   Unit tests & examples

Documentation
  DOCUMENTATION.py             800 lines   Complete reference
  QUICKSTART.py                600 lines   Setup guide
  README_MODULE.md             250 lines   Overview
  MODULE_INDEX.py              400 lines   File manifest

Configuration
  context.json                               Camera/zone settings

Total: ~5,500 lines of production-ready code with full documentation


SUPPORT MATRIX
────────────────────────────────────────────────────────────────────────

Issue Type              | Primary Resource           | Backup
─────────────────────────────────────────────────────────────────────
General help            | README_MODULE.md           | QUICKSTART.py
Setup problems          | QUICKSTART.py              | DOCUMENTATION.py
API reference           | DOCUMENTATION.py           | feature_engineering.py
Code examples           | test_feature_engineering.py| integration_example.py
Performance tuning      | DOCUMENTATION.py section 5 | MODULE_INDEX.py
Troubleshooting         | DOCUMENTATION.py section 6 | QUICKSTART.py section 10
Advanced usage          | DOCUMENTATION.py section 7 | test_feature_engineering.py


QUICK LINKS
────────────────────────────────────────────────────────────────────────

📖 View Module Overview:          python MODULE_INDEX.py
🚀 Quick Start Guide:              python QUICKSTART.py  
📚 Complete Documentation:         python DOCUMENTATION.py
🧪 Run Tests:                      python test_feature_engineering.py
▶️  Run Full Pipeline:              python integration_example.py
🔍 See Examples:                    python test_feature_engineering.py --examples


════════════════════════════════════════════════════════════════════════
Ready to use! Start with: python QUICKSTART.py
════════════════════════════════════════════════════════════════════════
"""

if __name__ == "__main__":
    print(COMMANDS)
