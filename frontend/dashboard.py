import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

# Add backend/src to path
import sys
_BACKEND_DIR = Path(__file__).parent.parent / "backend"
_SRC_DIR = _BACKEND_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from features import FrameFeatureExtractor
from risk_engine import RiskEngine

# ---------------------------------------------------------------------------
# Caching Resources
# ---------------------------------------------------------------------------

@st.cache_resource
def get_extractors(context_path, model_path, conf):
    # We need a dummy width/height for init, will update if needed
    # Better: initialize with a standard resolution or wait for first frame
    return FrameFeatureExtractor(context_path, 640, 480, model_path, conf)

@st.cache_resource
def get_risk_engine(context_path):
    return RiskEngine(context_path)

# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------

def draw_overlays(frame, zone_features, risk_results, extractor):
    """Draw zone polygons and metrics on the frame."""
    overlay = frame.copy()
    
    for zone_id, feat in zone_features.items():
        polygon = extractor._zones.get_polygon(zone_id)
        risk = risk_results.get(zone_id, {"risk_level": "SAFE", "risk_score": 0.0})
        
        # Color based on risk level
        if risk["risk_level"] == "HIGH_RISK":
            color = (0, 0, 255) # Red (BGR)
        elif risk["risk_level"] == "WARNING":
            color = (0, 255, 255) # Yellow
        else:
            color = (0, 255, 0) # Green
            
        # Draw translucent polygon
        cv2.fillPoly(overlay, [polygon], color)
        
        # Draw border
        cv2.polylines(frame, [polygon], True, color, 2)
        
        # Add Label
        moments = cv2.moments(polygon)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
            label = f"{zone_id}: {feat['people_count']} ppl | {risk['risk_level']}"
            cv2.putText(frame, label, (cx - 50, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Blend overlay
    alpha = 0.3
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame

# ---------------------------------------------------------------------------
# Dashboard Setup
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Crowd Risk Monitor", layout="wide")

st.title("🚀 AI Crowd Risk Monitoring System")
st.markdown("---")

# Sidebar
st.sidebar.header("Configuration")
video_file = st.sidebar.file_uploader("Upload Video", type=["mp4", "avi", "mov"])

# Sample Video Option
sample_videos = {
    "None": None,
    "Crowd Activity": "../database/raw/videos/Crowd-Activity-All.avi",
    "Abandoned Blob": "../database/raw/videos/abandoned-blob.avi"
}
selected_sample = st.sidebar.selectbox("Or select a Sample Video", list(sample_videos.keys()))

conf_threshold = st.sidebar.slider("YOLO Confidence", 0.1, 1.0, 0.5)

st.sidebar.subheader("Risk Thresholds")
safe_t = st.sidebar.slider("Safe Density (people/m²)", 0.5, 4.0, 2.0)
crit_t = st.sidebar.slider("Critical Density (people/m²)", 2.5, 8.0, 4.0)

# Paths
CONTEXT_PATH = "../backend/config/context.json"
MODEL_PATH = "../backend/yolov8n.pt"

# Layout
col_video, col_stats = st.columns([2, 1])

with col_stats:
    st.subheader("Live Metrics")
    metrics_placeholder = st.empty()
    st.subheader("Risk Timeline")
    chart_placeholder = st.empty()

with col_video:
    video_placeholder = st.empty()

# ---------------------------------------------------------------------------
# Processing Loop
# ---------------------------------------------------------------------------

video_source = None
if video_file:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(video_file.read())
    video_source = tfile.name
elif selected_sample != "None":
    video_source = sample_videos[selected_sample]

if video_source:
    cap = cv2.VideoCapture(video_source)
    
    if not cap.isOpened():
        st.error("Error opening video.")
    else:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Initialize Extractors
        extractor = FrameFeatureExtractor(CONTEXT_PATH, width, height, model_path=MODEL_PATH, conf=conf_threshold)
        risk_engine = get_risk_engine(CONTEXT_PATH)
        
        # Override thresholds from sidebar
        # (Injecting into RuleBasedScorer directly for demo purposes)
        for zid in risk_engine.scorer.zone_configs:
            risk_engine.scorer.zone_configs[zid]["safe_density"] = safe_t
            risk_engine.scorer.zone_configs[zid]["critical_density"] = crit_t

        history = {zid: [] for zid in extractor._zones.zone_ids}
        
        stop_button = st.sidebar.button("Stop Processing")
        
        while cap.isOpened() and not stop_button:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process Frame
            zone_features = extractor.process(frame)
            risk_results = risk_engine.score_frame(zone_features)
            
            # Update history for chart
            for zid, res in risk_results.items():
                history[zid].append(res["risk_score"])
                if len(history[zid]) > 50: # Keep last 50 frames
                    history[zid].pop(0)

            # Draw Overlays
            frame_viz = draw_overlays(frame, zone_features, risk_results, extractor)
            
            # Display Video
            video_placeholder.image(frame_viz, channels="BGR", use_container_width=True)
            
            # Display Metrics
            with metrics_placeholder.container():
                m_cols = st.columns(len(zone_features))
                for i, (zid, feat) in enumerate(zone_features.items()):
                    risk = risk_results[zid]
                    m_cols[i].metric(f"Zone {zid}", f"{feat['people_count']} People")
                    m_cols[i].caption(f"Density: {feat['density']:.2f}")
                    
                    # Sentiment color for risk level
                    color = "green"
                    if risk["risk_level"] == "HIGH_RISK": color = "red"
                    elif risk["risk_level"] == "WARNING": color = "orange"
                    
                    m_cols[i].markdown(f":{color}[**{risk['risk_level']}**]")
            
            # Update Chart
            fig, ax = plt.subplots(figsize=(6, 3))
            for zid, scores in history.items():
                ax.plot(scores, label=f"Zone {zid}")
            ax.set_ylim(0, 1.1)
            ax.set_ylabel("Risk Score")
            ax.legend()
            chart_placeholder.pyplot(fig)
            plt.close(fig)

        cap.release()
        st.success("Processing Completed.")
else:
    st.info("Please upload a video file to start monitoring.")
