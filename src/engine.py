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

import argparse
import sys
from pathlib import Path

import cv2

# Allow running directly from the src/ directory or from project root
_SRC_DIR = Path(__file__).parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from features import FrameFeatureExtractor
from risk_engine import RiskEngine


def _print_frame(frame_idx: int, zone_features: dict, risk_results: dict = None) -> None:
    """Pretty-print zone features and risk for a single frame."""
    print(f"\n── Frame {frame_idx:>5} " + "─" * 60)
    for zone_id, feat in zone_features.items():
        risk_str = ""
        if risk_results and zone_id in risk_results:
            r = risk_results[zone_id]
            risk_str = f" | RISK={r['risk_level']:9s} ({r['risk_score']:.2f})"

        print(
            f"  {zone_id:4s} | "
            f"count={feat['people_count']:3d}  "
            f"density={feat['density']:.2f}  "
            f"growth={feat['density_growth']:+.2f}  "
            f"vel={feat['avg_velocity']:.2f}  "
            f"var={feat['direction_variance']:.2f}"
            f"{risk_str}"
        )


def run_video(
    video_path: str,
    context_path: str,
    model_path: str = "yolov8n.pt",
    conf: float = 0.5,
    max_frames: int = None,
    show: bool = False,
) -> list:
    """
    Process a video file frame-by-frame and print zone features.

    Args:
        video_path:   Path to input .mp4 / .avi / etc.
        context_path: Path to config/context.json.
        model_path:   YOLOv8 weights path.
        conf:         Detection confidence threshold.
        max_frames:   Maximum frames to process (None = all).
        show:         Display annotated preview window.

    Returns:
        List of per-frame result dicts: {"frame": int, "zones": dict}.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video  : {video_path}")
    print(f"Resolution: {width}×{height}  |  Total frames: {total}")

    extractor = FrameFeatureExtractor(context_path, width, height, model_path, conf)
    risk_engine = RiskEngine(context_path) # Uses default models/risk_model.pkl
    results = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if max_frames and frame_idx > max_frames:
            break

        zone_features = extractor.process(frame)
        risk_results = risk_engine.score_frame(zone_features)
        
        _print_frame(frame_idx, zone_features, risk_results)
        results.append({
            "frame": frame_idx, 
            "zones": zone_features,
            "risk": risk_results
        })

        if show:
            cv2.imshow("Crowd Risk Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if show:
        cv2.destroyAllWindows()
    print(f"\nCompleted: {frame_idx} frames processed.")
    return results


def run_webcam(
    context_path: str,
    model_path: str = "yolov8n.pt",
    conf: float = 0.5,
    max_frames: int = 500,
    camera_index: int = 0,
) -> list:
    """
    Process live webcam feed and print zone features.

    Args:
        context_path:  Path to config/context.json.
        model_path:    YOLOv8 weights path.
        conf:          Detection confidence threshold.
        max_frames:    Stop after this many frames (safety limit).
        camera_index:  OpenCV camera index (0 = default webcam).

    Returns:
        List of per-frame result dicts: {"frame": int, "zones": dict}.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise IOError(f"Cannot open camera index {camera_index}")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Webcam  : index={camera_index}  |  Resolution: {width}×{height}")
    print("Press 'q' in the preview window to stop.")

    extractor = FrameFeatureExtractor(context_path, width, height, model_path, conf)
    risk_engine = RiskEngine(context_path)
    results = []
    frame_idx = 0

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        zone_features = extractor.process(frame)
        risk_results = risk_engine.score_frame(zone_features)

        _print_frame(frame_idx, zone_features, risk_results)
        results.append({
            "frame": frame_idx, 
            "zones": zone_features,
            "risk": risk_results
        })

        cv2.imshow("Crowd Risk Monitor — Webcam", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nCompleted: {frame_idx} frames processed.")
    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="engine",
        description="Crowd Risk Monitor — Core Video Intelligence Engine",
    )
    parser.add_argument(
        "--context",
        default="config/context.json",
        help="Path to context.json (default: config/context.json)",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLOv8 weights file (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Detection confidence threshold (default: 0.5)",
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--video",   metavar="PATH", help="Process a video file")
    mode.add_argument("--webcam",  action="store_true", help="Use live webcam feed")

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to process",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display a live preview window (video mode only)",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    if args.webcam:
        run_webcam(
            context_path=args.context,
            model_path=args.model,
            conf=args.conf,
            max_frames=args.max_frames or 500,
        )
    else:
        run_video(
            video_path=args.video,
            context_path=args.context,
            model_path=args.model,
            conf=args.conf,
            max_frames=args.max_frames,
            show=args.show,
        )


if __name__ == "__main__":
    main()
