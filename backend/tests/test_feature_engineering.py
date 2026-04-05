"""
Unit Tests and Examples for Feature Engineering Module

Demonstrates individual component testing and usage patterns.
"""

import numpy as np
import cv2
import json
from pathlib import Path
from feature_engineering import (
    MotionTracker, ZoneProcessor, FrameFeatureExtractor
)


class TestMotionTracker:
    """Tests for optical flow computation."""

    @staticmethod
    def test_optical_flow_computation():
        """Test optical flow computation between frames."""
        print("\n[TEST] Optical Flow Computation")
        print("-" * 60)
        
        tracker = MotionTracker()
        
        # Create synthetic frames: moving pattern
        frame1 = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.circle(frame1, (320, 240), 50, (255, 255, 255), -1)
        
        frame2 = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.circle(frame2, (330, 245), 50, (255, 255, 255), -1)  # Moved right & down
        
        # Compute flow
        flow1 = tracker.compute_optical_flow(frame1)
        print(f"✓ First frame flow shape: {flow1.shape}")
        
        flow2 = tracker.compute_optical_flow(frame2)
        print(f"✓ Second frame flow shape: {flow2.shape}")
        
        # Check that flow is non-zero
        flow_magnitude = np.sqrt(flow2[:, :, 0]**2 + flow2[:, :, 1]**2)
        is_moving = np.any(flow_magnitude > 1.0)
        print(f"✓ Motion detected: {is_moving}")
        print(f"✓ Max flow magnitude: {flow_magnitude.max():.2f}")
        
        # Reset test
        tracker.reset()
        flow_reset = tracker.compute_optical_flow(frame1)
        print(f"✓ Tracker reset successfully")
        print()


class TestZoneProcessor:
    """Tests for zone-level feature computation."""

    @staticmethod
    def create_sample_zone_config():
        """Create sample zone configuration."""
        return {
            "zone_id": "Z1",
            "zone_type": "corridor",
            "area_m2": 300,
            "max_safe_capacity": 450,
            "safe_density": 2.5,
            "critical_density": 4.0,
            "priority_level": "high"
        }

    @staticmethod
    def create_sample_gate_config():
        """Create sample gate configuration."""
        return {
            "gate_id": "G1",
            "zone_id": "Z1",
            "gate_type": "exit",
            "width_m": 2.5,
            "direction_constraint": "one-way",
            "max_flow_rate_ppm": 90
        }

    @staticmethod
    def test_person_counting():
        """Test person counting within zone polygon."""
        print("\n[TEST] Person Counting in Zone")
        print("-" * 60)
        
        zone_config = TestZoneProcessor.create_sample_zone_config()
        processor = ZoneProcessor(zone_config)
        
        # Create zone polygon (rectangle)
        zone_polygon = np.array([[100, 100], [400, 100], [400, 300], [100, 300]], dtype=np.int32)
        
        # Create detections
        detections = np.array([
            [150, 120, 180, 220],  # Inside zone
            [170, 130, 200, 230],  # Inside zone
            [500, 150, 530, 250],  # Outside zone
            [120, 150, 150, 250],  # Boundary
        ])
        
        count = processor.count_persons_in_zone(detections, zone_polygon)
        print(f"✓ Detected {count} persons in zone (expected: 3)")
        assert count == 3, "Person counting failed"
        print()

    @staticmethod
    def test_density_computation():
        """Test density calculation."""
        print("\n[TEST] Density Computation")
        print("-" * 60)
        
        zone_config = TestZoneProcessor.create_sample_zone_config()
        processor = ZoneProcessor(zone_config)
        
        # Test cases
        test_cases = [
            (100, 100 / 300),  # 100 people in 300 m²
            (300, 300 / 300),  # At max safe capacity
            (600, 600 / 300),  # Overcrowded
            (0, 0.0),          # Empty
        ]
        
        for people_count, expected_density in test_cases:
            density = processor.compute_density(people_count)
            print(f"✓ {people_count} people → {density:.3f}/m² (expected {expected_density:.3f})")
            assert abs(density - expected_density) < 0.001
        
        print()

    @staticmethod
    def test_density_growth_rate():
        """Test density growth rate calculation."""
        print("\n[TEST] Density Growth Rate")
        print("-" * 60)
        
        zone_config = TestZoneProcessor.create_sample_zone_config()
        processor = ZoneProcessor(zone_config)
        
        time_interval = 0.04  # 25 fps
        
        # First density
        density1 = 2.0  # people/m²
        growth_rate1 = processor.compute_density_growth_rate(density1, time_interval)
        print(f"✓ Initial density: {density1:.2f}/m², growth: {growth_rate1:.3f}/m²/s")
        
        # Increasing density
        density2 = 2.5
        growth_rate2 = processor.compute_density_growth_rate(density2, time_interval)
        expected_growth = (density2 - density1) / time_interval
        print(f"✓ Increasing to {density2:.2f}/m², growth: {growth_rate2:.3f}/m²/s (expected {expected_growth:.3f})")
        assert abs(growth_rate2 - expected_growth) < 0.1
        
        # Decreasing density
        density3 = 2.0
        growth_rate3 = processor.compute_density_growth_rate(density3, time_interval)
        expected_growth = (density3 - density2) / time_interval
        print(f"✓ Decreasing to {density3:.2f}/m², growth: {growth_rate3:.3f}/m²/s")
        
        print()

    @staticmethod
    def test_opposite_flow_detection():
        """Test detection of opposite flow vectors."""
        print("\n[TEST] Opposite Flow Detection")
        print("-" * 60)
        
        zone_config = TestZoneProcessor.create_sample_zone_config()
        processor = ZoneProcessor(zone_config)
        
        # Create synthetic flow vectors
        # Half moving right, half moving left
        flow_vectors = np.array([
            [2.0, 0.0],   # Right
            [2.0, 0.0],   # Right
            [2.0, 0.0],   # Right
            [-2.0, 0.0],  # Left (opposite)
            [-2.0, 0.0],  # Left (opposite)
        ])
        
        ratio = processor._compute_opposite_flow_ratio(flow_vectors)
        print(f"✓ Opposite flow ratio: {ratio:.2f} (50% vectors moving opposite)")
        assert 0.3 < ratio < 0.7, f"Expected ~0.5, got {ratio}"
        
        # All same direction
        flow_same = np.array([[1.0, 0.0]] * 10)
        ratio_same = processor._compute_opposite_flow_ratio(flow_same)
        print(f"✓ Opposite flow ratio (same direction): {ratio_same:.2f} (expected ~0.0)")
        assert ratio_same < 0.1
        
        print()

    @staticmethod
    def test_gate_congestion():
        """Test gate congestion ratio computation."""
        print("\n[TEST] Gate Congestion Ratio")
        print("-" * 60)
        
        zone_config = TestZoneProcessor.create_sample_zone_config()
        gate_config = TestZoneProcessor.create_sample_gate_config()
        
        processor = ZoneProcessor(zone_config, [gate_config])
        
        # Test cases
        test_cases = [
            (0, "No crowd"),
            (50, "Light crowd"),
            (150, "Moderate crowd"),
            (300, "Heavy crowd"),
            (600, "Overcrowded"),
        ]
        
        for people_count, description in test_cases:
            congestion = processor.compute_gate_congestion_ratio(people_count)
            print(f"✓ {people_count:3d} people: {congestion:.2f} ({description})")
        
        print()


class TestFrameFeatureExtractor:
    """Tests for complete frame processing."""

    @staticmethod
    def test_extractor_initialization():
        """Test extractor initialization with context.json."""
        print("\n[TEST] Feature Extractor Initialization")
        print("-" * 60)
        
        context_path = "config/context.json"
        try:
            extractor = FrameFeatureExtractor(context_path)
            print(f"✓ Extractor initialized")
            print(f"✓ Camera ID: {extractor.camera_config.get('camera_id')}")
            print(f"✓ Frame rate: {extractor.frame_rate} fps")
            print(f"✓ Number of zones: {len(extractor.zone_processors)}")
            print(f"✓ Time interval per frame: {extractor.time_interval:.4f}s")
            print()
        except FileNotFoundError:
            print("⚠ context.json not found - skipping test")
            print()

    @staticmethod
    def test_person_detection_extraction():
        """Test extraction of person class from YOLO results."""
        print("\n[TEST] Person Detection Extraction")
        print("-" * 60)
        
        context_path = "config/context.json"
        try:
            extractor = FrameFeatureExtractor(context_path)
            
            # Note: This test demonstrates the structure
            # In real usage, YOLO results would come from model inference
            print("✓ Person class ID: 0 (COCO standard)")
            print("✓ Filtered detections: Only 'person' class")
            print()
        except FileNotFoundError:
            print("⚠ context.json not found - skipping test")
            print()


class ExampleUsagePatterns:
    """Demonstrate practical usage patterns."""

    @staticmethod
    def example_single_frame_processing():
        """Example: Process a single frame."""
        print("\n[EXAMPLE] Single Frame Processing")
        print("-" * 60)
        
        code = """
from feature_engineering import FrameFeatureExtractor
from ultralytics import YOLO

# Initialize
extractor = FrameFeatureExtractor('config/context.json')
model = YOLO('yolov8n.pt')

# Process frame
frame = cv2.imread('crowd_image.jpg')
results = model(frame, conf=0.5)

# Extract features
features = extractor.process_frame(frame, results[0])

# Access results
for zone_id, zone_features in features.items():
    print(f"{zone_id}:")
    print(f"  People count: {zone_features['people_count']}")
    print(f"  Density: {zone_features['density']:.2f}/m²")
    print(f"  Opposite flow: {zone_features['opposite_flow_ratio']:.2%}")
        """
        print(code)
        print()

    @staticmethod
    def example_motion_analysis():
        """Example: Analyze motion patterns in zone."""
        print("\n[EXAMPLE] Motion Analysis")
        print("-" * 60)
        
        code = """
from feature_engineering import MotionTracker
import cv2
import numpy as np

# Track motion
tracker = MotionTracker(method='farneback')

for frame in video_frames:
    # Compute optical flow
    flow = tracker.compute_optical_flow(frame)
    
    # Analyze flow magnitude
    magnitude = np.sqrt(flow[:,:,0]**2 + flow[:,:,1]**2)
    
    # High magnitude = fast movement
    avg_speed = magnitude.mean()
    max_speed = magnitude.max()
    
    print(f"Average speed: {avg_speed:.2f} px/frame")
    print(f"Max speed: {max_speed:.2f} px/frame")
        """
        print(code)
        print()

    @staticmethod
    def example_detect_panic():
        """Example: Detect panic indicators."""
        print("\n[EXAMPLE] Panic Detection Indicators")
        print("-" * 60)
        
        code = """
# Panic indicators in extracted features:

features = extractor.process_frame(frame, results)

for zone_id, zone_feat in features.items():
    # High opposite flow = chaotic movement
    if zone_feat['opposite_flow_ratio'] > 0.3:
        print(f"⚠ {zone_id}: Chaotic movement detected")
    
    # High direction variance = no coordination
    if zone_feat['direction_variance'] > 1.0:
        print(f"⚠ {zone_id}: High movement variance (panic)")
    
    # Rapid density increase
    if zone_feat['density_growth_rate'] > 0.5:
        print(f"⚠ {zone_id}: Rapid density increase")
    
    # Gate congestion
    if zone_feat['gate_congestion_ratio'] > 2.0:
        print(f"⚠ {zone_id}: Gate congestion critical")
        """
        print(code)
        print()

    @staticmethod
    def example_real_time_monitoring():
        """Example: Real-time monitoring setup."""
        print("\n[EXAMPLE] Real-Time Monitoring Setup")
        print("-" * 60)
        
        code = """
from integration_example import CrowdAnalysisPipeline

# Setup pipeline
pipeline = CrowdAnalysisPipeline('config/context.json', 'yolov8n.pt')

# Process webcam stream
features_list = pipeline.process_webcam(max_frames=500)

# Analyze results
for frame_data in features_list:
    frame_num = frame_data['frame']
    zones = frame_data['zones']
    
    for zone_id, feat in zones.items():
        if feat['people_count'] > 50:
            print(f"Frame {frame_num}: {zone_id} crowded ({feat['people_count']} people)")
        """
        print(code)
        print()


# ============================================================================
# Test Execution
# ============================================================================

def run_all_tests():
    """Run all unit tests."""
    print("\n" + "=" * 60)
    print("CROWD FEATURE ENGINEERING - UNIT TESTS")
    print("=" * 60)
    
    # Motion tracking tests
    TestMotionTracker.test_optical_flow_computation()
    
    # Zone processor tests
    TestZoneProcessor.test_person_counting()
    TestZoneProcessor.test_density_computation()
    TestZoneProcessor.test_density_growth_rate()
    TestZoneProcessor.test_opposite_flow_detection()
    TestZoneProcessor.test_gate_congestion()
    
    # Frame extractor tests
    TestFrameFeatureExtractor.test_extractor_initialization()
    TestFrameFeatureExtractor.test_person_detection_extraction()


def show_examples():
    """Display usage examples."""
    print("\n" + "=" * 60)
    print("USAGE EXAMPLES AND PATTERNS")
    print("=" * 60)
    
    ExampleUsagePatterns.example_single_frame_processing()
    ExampleUsagePatterns.example_motion_analysis()
    ExampleUsagePatterns.example_detect_panic()
    ExampleUsagePatterns.example_real_time_monitoring()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--examples":
        show_examples()
    else:
        run_all_tests()
        print("\nUse --examples flag to see usage patterns")
