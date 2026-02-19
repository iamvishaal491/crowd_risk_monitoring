"""
Integration Example: Feature Engineering Module with YOLOv8 Detection

Demonstrates real-time crowd feature extraction from video input.
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from feature_engineering import FrameFeatureExtractor, extract_features
import json


class CrowdAnalysisPipeline:
    """
    End-to-end pipeline for crowd analysis from video input.
    
    Integrates YOLO detection with feature engineering module.
    """

    def __init__(self, context_path: str, model_path: str = "yolov8n.pt"):
        """
        Initialize the crowd analysis pipeline.
        
        Args:
            context_path: Path to context.json configuration
            model_path: Path to YOLOv8 model weights
        """
        self.context_path = context_path
        self.model = YOLO(model_path)
        self.feature_extractor = FrameFeatureExtractor(context_path)
        
        # Load context for reference
        with open(context_path, 'r') as f:
            self.context = json.load(f)
        
        self.camera_config = self.context.get("camera", {})
        
        # Visualization settings
        self.show_visualization = False
        self.draw_zones = False

    def process_video(
        self,
        video_path: str,
        output_path: str = None,
        max_frames: int = None,
        confidence_threshold: float = 0.5
    ) -> list:
        """
        Process video file and extract features for each frame.
        
        Args:
            video_path: Path to input video
            output_path: Optional path to save annotated video
            max_frames: Maximum frames to process (None for all)
            confidence_threshold: YOLO detection confidence threshold
            
        Returns:
            List of feature dictionaries per frame
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"\nVideo Info:")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Total Frames: {total_frames}")

        # Setup output video writer if requested
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # Define zone polygons (customize for your camera setup)
        zone_polygons = self._define_zone_polygons(width, height)

        all_features = []
        frame_count = 0

        print(f"\nProcessing video...\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if max_frames and frame_count > max_frames:
                break

            # YOLO detection
            results = self.model(
                frame,
                conf=confidence_threshold,
                verbose=False
            )

            # Extract features
            features = extract_features(
                frame,
                results[0],
                self.context_path,
                zone_polygons,
                self.feature_extractor
            )

            all_features.append({
                "frame": frame_count,
                "timestamp": frame_count / fps,
                "zones": features
            })

            # Visualization
            if self.show_visualization or output_path:
                frame_annotated = self._annotate_frame(
                    frame, results[0], zone_polygons, features
                )
                
                if self.show_visualization:
                    cv2.imshow("Crowd Analysis", frame_annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                if out:
                    out.write(frame_annotated)

            # Progress
            if frame_count % 30 == 0:
                print(f"Processed frame {frame_count}/{total_frames}")

        cap.release()
        if out:
            out.release()
        if self.show_visualization:
            cv2.destroyAllWindows()

        print(f"\nProcessing completed: {frame_count} frames")
        if output_path:
            print(f"Output saved to: {output_path}")

        return all_features

    def process_webcam(
        self,
        max_frames: int = 300,
        confidence_threshold: float = 0.5
    ) -> list:
        """
        Process live webcam feed.
        
        Args:
            max_frames: Maximum frames to process
            confidence_threshold: YOLO detection confidence threshold
            
        Returns:
            List of feature dictionaries
        """
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            raise IOError("Cannot open webcam")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Define zone polygons
        zone_polygons = self._define_zone_polygons(width, height)

        all_features = []
        frame_count = 0

        print(f"Webcam Resolution: {width}x{height}")
        print("Press 'q' to stop...\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count > max_frames:
                break

            # YOLO detection
            results = self.model(frame, conf=confidence_threshold, verbose=False)

            # Extract features
            features = extract_features(
                frame,
                results[0],
                self.context_path,
                zone_polygons,
                self.feature_extractor
            )

            all_features.append({
                "frame": frame_count,
                "zones": features
            })

            # Annotate and display
            frame_annotated = self._annotate_frame(
                frame, results[0], zone_polygons, features
            )
            cv2.imshow("Crowd Analysis - Webcam", frame_annotated)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        print(f"\nCaptured {frame_count} frames")
        return all_features

    def _define_zone_polygons(self, width: int, height: int) -> dict:
        """
        Define zone polygons for feature extraction.
        
        In production, these should come from calibration or detailed config.
        This example splits frame into zones based on context zones.
        
        Args:
            width: Frame width
            height: Frame height
            
        Returns:
            Dictionary mapping zone_id to polygon vertices
        """
        zones_config = self.context.get("zones", [])
        zone_polygons = {}

        if len(zones_config) == 1:
            # Single zone: entire frame
            zone_id = zones_config[0]["zone_id"]
            zone_polygons[zone_id] = np.array(
                [[0, 0], [width, 0], [width, height], [0, height]],
                dtype=np.int32
            )
        elif len(zones_config) == 2:
            # Two zones: split horizontally
            z1_id = zones_config[0]["zone_id"]
            z2_id = zones_config[1]["zone_id"]
            
            mid_w = width // 2
            zone_polygons[z1_id] = np.array(
                [[0, 0], [mid_w, 0], [mid_w, height], [0, height]],
                dtype=np.int32
            )
            zone_polygons[z2_id] = np.array(
                [[mid_w, 0], [width, 0], [width, height], [mid_w, height]],
                dtype=np.int32
            )
        else:
            # Multiple zones: split into grid
            zones_per_row = min(2, len(zones_config))
            cell_w = width // zones_per_row
            cell_h = height // ((len(zones_config) + zones_per_row - 1) // zones_per_row)
            
            for idx, zone_config in enumerate(zones_config):
                row = idx // zones_per_row
                col = idx % zones_per_row
                
                x1, y1 = col * cell_w, row * cell_h
                x2, y2 = x1 + cell_w, y1 + cell_h
                
                zone_polygons[zone_config["zone_id"]] = np.array(
                    [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                    dtype=np.int32
                )

        return zone_polygons

    def _annotate_frame(
        self,
        frame: np.ndarray,
        yolo_results,
        zone_polygons: dict,
        features: dict
    ) -> np.ndarray:
        """
        Annotate frame with detections, zones, and features.
        
        Args:
            frame: Input frame
            yolo_results: YOLO detection results
            zone_polygons: Zone boundary polygons
            features: Extracted features per zone
            
        Returns:
            Annotated frame
        """
        frame_copy = frame.copy()
        
        # Draw zone boundaries
        for zone_id, polygon in zone_polygons.items():
            cv2.polylines(frame_copy, [polygon], True, (0, 255, 0), 2)
            cv2.putText(
                frame_copy, zone_id,
                tuple(polygon[0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

        # Draw YOLO detections (persons only)
        person_class_id = 0
        if hasattr(yolo_results, 'boxes') and yolo_results.boxes is not None:
            for box in yolo_results.boxes:
                if int(box.cls[0]) == person_class_id:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = box.conf[0].item()
                    
                    # Draw box
                    cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(
                        frame_copy,
                        f"Person {confidence:.2f}",
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 0, 255), 1
                    )

        # Draw feature text for each zone
        y_offset = 30
        for zone_id, zone_features in features.items():
            text_lines = [
                f"Zone: {zone_id}",
                f"People: {zone_features['people_count']}",
                f"Density: {zone_features['density']:.2f}/m²",
                f"Avg Velocity: {zone_features['avg_velocity']:.2f}",
                f"Opposite Flow: {zone_features['opposite_flow_ratio']:.2f}",
                f"Gate Congestion: {zone_features['gate_congestion_ratio']:.2f}"
            ]
            
            for line in text_lines:
                cv2.putText(
                    frame_copy, line,
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 0), 1
                )
                y_offset += 20

        return frame_copy


# ============================================================================
# Example Usage
# ============================================================================

def main():
    """
    Example usage of the CrowdAnalysisPipeline.
    """
    
    # Configuration
    context_path = "config/context.json"
    model_path = "yolov8n.pt"  # nano model for speed
    
    # Initialize pipeline
    pipeline = CrowdAnalysisPipeline(context_path, model_path)
    pipeline.show_visualization = True
    
    # Option 1: Process video file
    # Uncomment to use:
    # video_path = "path/to/video.mp4"
    # features = pipeline.process_video(
    #     video_path,
    #     output_path="output_annotated.mp4",
    #     max_frames=500,
    #     confidence_threshold=0.5
    # )
    # print("\nExtracted features for", len(features), "frames")
    
    # Option 2: Process live webcam
    print("Starting webcam processing...")
    features = pipeline.process_webcam(max_frames=300)
    print("\nExtracted features for", len(features), "frames")
    
    # Option 3: Single frame processing
    # features = extract_features(frame, yolo_results, context_path)


if __name__ == "__main__":
    main()
