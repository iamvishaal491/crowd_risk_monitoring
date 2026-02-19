import json
from typing import Dict, Tuple

# Risk Levels
SAFE = "SAFE"
WARNING = "WARNING"
HIGH_RISK = "HIGH_RISK"

class RuleBasedScorer:
    """
    Implements rule-based risk classification and weighted risk scoring.
    """

    def __init__(self, context_path: str):
        with open(context_path, "r") as f:
            self.context = json.load(f)
        
        self.zone_configs = {z["zone_id"]: z for z in self.context["zones"]}

    def score(self, zone_id: str, features: Dict[str, float]) -> Tuple[str, float]:
        """
        Convert features -> risk level and score for a specific zone.
        """
        config = self.zone_configs.get(zone_id, {})
        safe_threshold = config.get("safe_density", 2.0)
        critical_threshold = config.get("critical_density", 4.0)

        density = features.get("density", 0.0)
        growth = features.get("density_growth", 0.0)
        velocity = features.get("avg_velocity", 0.0)
        variance = features.get("direction_variance", 0.0)

        # 1. Classification Logic
        risk_level = SAFE
        if density > critical_threshold and velocity > 2.0: # Threshold for 'high' velocity
            risk_level = HIGH_RISK
        elif density > safe_threshold and growth > 0:
            risk_level = WARNING
        elif density > safe_threshold:
            # If density is high but growth is not increasing, maybe still WARNING?
            # Master prompt says: WARNING: density > safe_threshold AND density_growth increasing
            risk_level = WARNING if growth > 0 else SAFE
            # Let's refine based on the prompt's exact words:
            # - SAFE: density < safe_threshold
            # - WARNING: density > safe_threshold AND density_growth increasing
            # - HIGH_RISK: density > critical_threshold AND avg_velocity high
            
            # Re-applying strictly:
            if density > critical_threshold and velocity > 2.0:
                risk_level = HIGH_RISK
            elif density > safe_threshold and growth > 0:
                risk_level = WARNING
            else:
                risk_level = SAFE

        # 2. Score Calculation (Weighted Formula)
        # Normalisation constants (estimated based on typical ranges)
        norm_density = min(density / critical_threshold, 1.5)
        norm_growth = min(max(growth, 0) / 1.0, 1.5)
        norm_velocity = min(velocity / 5.0, 1.5)
        norm_variance = min(variance / 2.0, 1.5)

        risk_score = (
            0.4 * norm_density +
            0.3 * norm_growth +
            0.2 * norm_velocity +
            0.1 * norm_variance
        )

        return risk_level, float(min(max(risk_score, 0.0), 1.0))

    def score_all(self, zone_features: Dict[str, Dict]) -> Dict[str, Dict]:
        """
        Apply scoring to all zones in a frame.
        """
        results = {}
        for zone_id, features in zone_features.items():
            level, score = self.score(zone_id, features)
            results[zone_id] = {
                "risk_level": level,
                "risk_score": score
            }
        return results
