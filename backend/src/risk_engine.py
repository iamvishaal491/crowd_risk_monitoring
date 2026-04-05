from typing import Dict
from risk_scorer import RuleBasedScorer
import risk_model

class RiskEngine:
    """
    Orchestrates Rule-Based and ML-based risk scoring.
    Automatically falls back to rule-based if ML model is missing.
    """

    def __init__(self, context_path: str, model_path: str = "models/risk_model.pkl"):
        self.scorer = RuleBasedScorer(context_path)
        self.model = risk_model.load_model(model_path)
        self.is_ml_active = self.model is not None

    def score_frame(self, zone_features: Dict[str, Dict]) -> Dict[str, Dict]:
        """
        Process all zones in a frame and return risk classifications.
        """
        if self.is_ml_active:
            results = {}
            for zone_id, features in zone_features.items():
                level, score = risk_model.predict_risk(self.model, features)
                results[zone_id] = {
                    "risk_level": level,
                    "risk_score": score
                }
            return results
        else:
            return self.scorer.score_all(zone_features)
