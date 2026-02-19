import json
import sys
from pathlib import Path

# Allow running from project root
_ROOT = Path(__file__).parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


# -----------------------------
# STEP 1: Load Context File
# -----------------------------
def load_context(path):
    try:
        with open(path, "r") as file:
            context = json.load(file)
            return context
    except FileNotFoundError:
        print("Context file not found.")
        sys.exit(1)
    except json.JSONDecodeError:
        print("Invalid JSON format.")
        sys.exit(1)


# -----------------------------
# STEP 2: Validate Zones
# -----------------------------
def validate_zones(zones):
    zone_ids = set()

    for zone in zones:
        zone_id = zone["zone_id"]
        area = zone["area_m2"]
        safe_density = zone["safe_density"]
        critical_density = zone["critical_density"]

        if area <= 0:
            raise ValueError(f"Zone {zone_id}: area must be > 0")

        if safe_density <= 0:
            raise ValueError(f"Zone {zone_id}: safe density must be > 0")

        if critical_density <= safe_density:
            raise ValueError(
                f"Zone {zone_id}: critical density must be greater than safe density"
            )

        zone_ids.add(zone_id)

    return zone_ids


# -----------------------------
# STEP 3: Validate Gates
# -----------------------------
def validate_gates(gates, zone_ids):
    valid_gate_types = {"entry", "exit", "both"}

    for gate in gates:
        gate_id = gate["gate_id"]
        zone_id = gate["zone_id"]
        width = gate["width_m"]
        flow_rate = gate["max_flow_rate_ppm"]
        gate_type = gate["gate_type"]

        if zone_id not in zone_ids:
            raise ValueError(
                f"Gate {gate_id}: refers to unknown zone {zone_id}"
            )

        if width <= 0:
            raise ValueError(f"Gate {gate_id}: width must be > 0")

        if flow_rate <= 0:
            raise ValueError(f"Gate {gate_id}: flow rate must be > 0")

        if gate_type not in valid_gate_types:
            raise ValueError(
                f"Gate {gate_id}: invalid gate type '{gate_type}'"
            )


# -----------------------------
# STEP 4: Pretty Print Context
# -----------------------------
def print_context(context):
    camera = context["camera"]
    zones = context["zones"]
    gates = context["gates"]

    print("\nCamera Info")
    print("----------------")
    for k, v in camera.items():
        print(f"{k}: {v}")

    print("\nZones")
    print("----------------")
    for zone in zones:
        print(
            f"{zone['zone_id']} | "
            f"type={zone['zone_type']} | "
            f"area={zone['area_m2']} m² | "
            f"safe_density={zone['safe_density']} | "
            f"critical_density={zone['critical_density']}"
        )

    print("\nGates")
    print("----------------")
    for gate in gates:
        print(
            f"{gate['gate_id']} | "
            f"zone={gate['zone_id']} | "
            f"type={gate['gate_type']} | "
            f"width={gate['width_m']} m | "
            f"flow={gate['max_flow_rate_ppm']} ppm"
        )


# -----------------------------
# STEP 5: Risk Engine Demo
# -----------------------------
def demo_risk_engine(context_path: str) -> None:
    """
    Demonstrate the RiskEngine with synthetic per-zone features.

    Shows both fallback (rule-based) path and the output schema:
        {"zone_id": {"risk_level": str, "risk_score": float}}
    """
    try:
        from risk_engine import RiskEngine
    except ImportError:
        print("\n[Risk Engine] src/ not on path — skipping demo.")
        return

    print("\nRisk Engine Demo")
    print("----------------")

    engine = RiskEngine(context_path, model_path="models/risk_model.pkl")

    # Simulated feature output from FrameFeatureExtractor.process(frame)
    dummy_zone_features = {
        "Z1": {
            "people_count":       45,
            "density":            2.80,
            "density_growth":     0.18,
            "avg_velocity":       1.75,
            "direction_variance": 0.52,
        },
        "Z2": {
            "people_count":       5,
            "density":            0.10,
            "density_growth":     0.00,
            "avg_velocity":       0.20,
            "direction_variance": 0.04,
        },
    }

    risk_result = engine.score_frame(dummy_zone_features)

    for zone_id, risk in risk_result.items():
        print(
            f"  {zone_id} | "
            f"level={risk['risk_level']:10s} | "
            f"score={risk['risk_score']:.4f}"
        )


# -----------------------------
# MAIN EXECUTION
# -----------------------------
def main():
    context_path = "config/context.json"
    context = load_context(context_path)

    print_context(context)

    zone_ids = validate_zones(context["zones"])
    validate_gates(context["gates"], zone_ids)

    print("\nContext loaded and validated successfully.")
    print("Environment is ready for analysis.\n")

    demo_risk_engine(context_path)


if __name__ == "__main__":
    main()
