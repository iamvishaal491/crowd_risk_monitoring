"""
Tests for Segment 2 — Risk Scoring Engine.

Tests cover rule-based scoring, ML model train/load/predict,
the unified RiskEngine (fallback + ML path), and the output schema.
No video, GPU, or YOLO model is required.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Allow importing from src/
SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

CONFIG_PATH = str(Path(__file__).parent.parent / "config" / "context.json")
CSV_PATH    = str(Path(__file__).parent.parent / "data" / "synthetic_risk_data.csv")
MODEL_PATH  = str(Path(__file__).parent.parent / "models" / "risk_model.pkl")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_features():
    return {"people_count": 5,  "density": 0.10, "density_growth": 0.00,
            "avg_velocity": 0.20, "direction_variance": 0.05}

def _warning_features():
    return {"people_count": 50, "density": 2.80, "density_growth": 0.20,
            "avg_velocity": 1.80, "direction_variance": 0.55}

def _high_risk_features():
    return {"people_count": 80, "density": 4.50, "density_growth": 1.00,
            "avg_velocity": 5.00, "direction_variance": 2.00}


# ---------------------------------------------------------------------------
# 1. RuleBasedScorer
# ---------------------------------------------------------------------------

class TestRuleBasedScorer:
    def test_safe_classification(self):
        from risk_scorer import RuleBasedScorer, SAFE
        scorer = RuleBasedScorer(CONFIG_PATH)
        level, score = scorer.score("Z1", _safe_features())
        assert level == SAFE, f"Expected SAFE, got {level}"
        assert 0.0 <= score <= 1.0

    def test_warning_classification(self):
        from risk_scorer import RuleBasedScorer, WARNING
        scorer = RuleBasedScorer(CONFIG_PATH)
        level, score = scorer.score("Z1", _warning_features())
        assert level == WARNING, f"Expected WARNING, got {level}"
        assert 0.0 <= score <= 1.0

    def test_high_risk_classification(self):
        from risk_scorer import RuleBasedScorer, HIGH_RISK
        scorer = RuleBasedScorer(CONFIG_PATH)
        level, score = scorer.score("Z1", _high_risk_features())
        assert level == HIGH_RISK, f"Expected HIGH_RISK, got {level}"
        assert 0.0 <= score <= 1.0

    def test_risk_score_always_in_range(self):
        from risk_scorer import RuleBasedScorer
        scorer = RuleBasedScorer(CONFIG_PATH)
        for features in [_safe_features(), _warning_features(), _high_risk_features()]:
            _, score = scorer.score("Z1", features)
            assert 0.0 <= score <= 1.0, f"Risk score out of [0,1]: {score}"

    def test_score_all_returns_all_zones(self):
        from risk_scorer import RuleBasedScorer
        scorer = RuleBasedScorer(CONFIG_PATH)
        zone_features = {
            "Z1": _safe_features(),
            "Z2": _warning_features(),
        }
        result = scorer.score_all(zone_features)
        assert "Z1" in result
        assert "Z2" in result
        assert set(result["Z1"].keys()) == {"risk_level", "risk_score"}
        assert set(result["Z2"].keys()) == {"risk_level", "risk_score"}


# ---------------------------------------------------------------------------
# 2. Risk Model (ML)
# ---------------------------------------------------------------------------

class TestRiskModel:
    def test_load_model_returns_none_when_missing(self, tmp_path):
        from risk_model import load_model
        result = load_model(str(tmp_path / "nonexistent.pkl"))
        assert result is None

    def test_train_and_predict(self, tmp_path):
        """Train on the synthetic CSV and verify predict_risk returns a valid label."""
        pytest.importorskip("sklearn", reason="scikit-learn not installed — skip ML test")
        pytest.importorskip("pandas",  reason="pandas not installed — skip ML test")

        from risk_model import train_model_from_csv, predict_risk, LABEL_MAP

        model_dest = str(tmp_path / "risk_model.pkl")
        model = train_model_from_csv(CSV_PATH, save_path=model_dest)

        # Predict on a clearly high-risk sample
        risk_level, confidence = predict_risk(model, _high_risk_features())
        assert risk_level in LABEL_MAP.values(), f"Unexpected risk level: {risk_level}"
        assert 0.0 <= confidence <= 1.0

    def test_load_and_predict_after_train(self, tmp_path):
        """End-to-end: train → save → load → predict."""
        pytest.importorskip("sklearn", reason="scikit-learn not installed — skip ML test")
        pytest.importorskip("pandas",  reason="pandas not installed — skip ML test")

        from risk_model import train_model_from_csv, load_model, predict_risk, LABEL_MAP

        dest = str(tmp_path / "model.pkl")
        train_model_from_csv(CSV_PATH, save_path=dest)

        loaded = load_model(dest)
        assert loaded is not None, "Model should load successfully after training"

        risk_level, confidence = predict_risk(loaded, _safe_features())
        assert risk_level in LABEL_MAP.values()
        assert 0.0 <= confidence <= 1.0


# ---------------------------------------------------------------------------
# 3. RiskEngine (unified entry point)
# ---------------------------------------------------------------------------

class TestRiskEngine:
    def test_fallback_mode_when_no_model(self, tmp_path):
        """Without a model file, engine must use rule-based scoring."""
        from risk_engine import RiskEngine
        engine = RiskEngine(CONFIG_PATH, model_path=str(tmp_path / "no_model.pkl"))
        assert engine.is_ml_active is False

    def test_output_schema_fallback(self, tmp_path):
        """Output dict must have risk_level (str) and risk_score (float) for each zone."""
        from risk_engine import RiskEngine
        engine = RiskEngine(CONFIG_PATH, model_path=str(tmp_path / "no_model.pkl"))

        zone_features = {"Z1": _safe_features(), "Z2": _high_risk_features()}
        result = engine.score_frame(zone_features)

        assert set(result.keys()) == {"Z1", "Z2"}
        for zone_id, risk in result.items():
            assert "risk_level"  in risk, f"Missing risk_level for {zone_id}"
            assert "risk_score"  in risk, f"Missing risk_score for {zone_id}"
            assert isinstance(risk["risk_level"],  str),   "risk_level must be str"
            assert isinstance(risk["risk_score"],  float), "risk_score must be float"
            assert risk["risk_level"] in {"SAFE", "WARNING", "HIGH_RISK"}
            assert 0.0 <= risk["risk_score"] <= 1.0

    def test_ml_mode_when_model_present(self, tmp_path):
        """After training, engine must switch to ML mode."""
        pytest.importorskip("sklearn", reason="scikit-learn not installed — skip ML test")
        pytest.importorskip("pandas",  reason="pandas not installed — skip ML test")

        from risk_model import train_model_from_csv
        from risk_engine import RiskEngine

        dest = str(tmp_path / "risk_model.pkl")
        train_model_from_csv(CSV_PATH, save_path=dest)

        engine = RiskEngine(CONFIG_PATH, model_path=dest)
        assert engine.is_ml_active is True

        zone_features = {"Z1": _high_risk_features(), "Z2": _safe_features()}
        result = engine.score_frame(zone_features)

        for zone_id, risk in result.items():
            assert risk["risk_level"] in {"SAFE", "WARNING", "HIGH_RISK"}
            assert 0.0 <= risk["risk_score"] <= 1.0


# ---------------------------------------------------------------------------
# End of tests
# ---------------------------------------------------------------------------
