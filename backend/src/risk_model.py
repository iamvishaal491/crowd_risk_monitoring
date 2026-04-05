import pickle
import os
from typing import Dict, Tuple, Optional
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Map numeric labels to strings
LABEL_MAP = {
    0: "SAFE",
    1: "WARNING",
    2: "HIGH_RISK"
}

def train_model_from_csv(csv_path: str, save_path: str = "models/risk_model.pkl"):
    """
    Train a RandomForest classifier on synthetic data and save to disk.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV for training not found: {csv_path}")

    df = pd.read_csv(csv_path)
    X = df[["density", "density_growth", "avg_velocity", "direction_variance"]]
    y = df["label"]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(model, f)
    
    return model

def load_model(model_path: str) -> Optional[RandomForestClassifier]:
    """
    Load the trained model from disk.
    """
    if not os.path.exists(model_path):
        return None
    
    try:
        with open(model_path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None

def predict_risk(model, features: Dict[str, float]) -> Tuple[str, float]:
    """
    Predict risk level and return (label, confidence).
    """
    X = pd.DataFrame([{
        "density": features.get("density", 0.0),
        "density_growth": features.get("density_growth", 0.0),
        "avg_velocity": features.get("avg_velocity", 0.0),
        "direction_variance": features.get("direction_variance", 0.0)
    }])

    probs = model.predict_proba(X)[0]
    label_idx = model.predict(X)[0]
    
    risk_level = LABEL_MAP.get(label_idx, "SAFE")
    confidence = float(max(probs))

    return risk_level, confidence
