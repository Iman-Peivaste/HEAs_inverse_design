"""
Agent tools: predict_phase (composition -> phase probabilities).
Loads surrogate model, scaler, and label encoder once at import.
Inference runs on CPU; GPU-trained models are switched to CPU at load time to avoid device-mismatch warnings.
"""
import pickle
import warnings
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent

# Lazy load to avoid failing if models not yet trained
_model = None
_scaler = None
_le = None


def _set_xgb_cpu(model):
    """Set XGBoost booster(s) to CPU for inference (avoids device-mismatch warnings)."""
    try:
        if hasattr(model, "calibrated_classifiers_"):
            for cal in model.calibrated_classifiers_:
                est = getattr(cal, "estimator", cal)
                if hasattr(est, "get_booster"):
                    est.get_booster().set_param({"device": "cpu"})
            return
        if hasattr(model, "get_booster"):
            model.get_booster().set_param({"device": "cpu"})
    except Exception:
        pass


def _load_artifacts():
    global _model, _scaler, _le
    if _model is not None:
        return
    models_dir = _ROOT / "surrogate/models"
    with open(models_dir / "xgb_calibrated.pkl", "rb") as f:
        _model = pickle.load(f)
    _set_xgb_cpu(_model)
    with open(models_dir / "scaler.pkl", "rb") as f:
        _scaler = pickle.load(f)
    with open(models_dir / "label_encoder.pkl", "rb") as f:
        _le = pickle.load(f)


def predict_phase(composition: dict) -> dict:
    """
    Input:  {element_symbol: atomic_fraction, ...}
    Output: {phase_name: probability, ..., 'predicted_phase': str}

    Internally: compute_descriptors() → StandardScaler → calibrated XGBoost
    """
    from descriptors.compute_descriptors import DESCRIPTOR_COLS, compute_descriptors

    _load_artifacts()
    descriptors = compute_descriptors(composition)
    X = np.array([[descriptors[col] for col in DESCRIPTOR_COLS]])
    X_scaled = _scaler.transform(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        probs = _model.predict_proba(X_scaled)[0]
    result = {
        phase: float(prob) for phase, prob in zip(_le.classes_, probs)
    }
    result["predicted_phase"] = _le.classes_[np.argmax(probs)]
    return result


def validate_composition(composition: dict) -> dict:
    """
    Input:  {element_symbol: fraction, ...}
    Output: {valid: bool, issues: list, num_elements: int, fraction_sum: float}
    """
    issues = []
    fraction_sum = sum(composition.values())
    num_elements = sum(1 for v in composition.values() if v > 0.005)

    if abs(fraction_sum - 1.0) > 0.02:
        issues.append(
            f"Fractions sum to {fraction_sum:.4f}, expected 1.0 ±0.02"
        )
    if num_elements < 4:
        issues.append(
            f"Only {num_elements} elements with fraction >0.5%. HEAs need ≥4."
        )
    if num_elements > 7:
        issues.append(
            f"{num_elements} elements — consider reducing to ≤7 for HEA convention"
        )
    if any(v > 0.5 for v in composition.values()):
        bad = [el for el, v in composition.items() if v > 0.5]
        issues.append(f"Elements exceeding 50%: {bad}")
    if any(v < 0 for v in composition.values()):
        issues.append("Negative fractions detected")

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "num_elements": num_elements,
        "fraction_sum": round(fraction_sum, 4),
    }


def suggest_next_composition_tool(
    target_phase: str,
    observations: list,
    random_state: int = 42,
) -> dict:
    """Thin wrapper that imports from optimizer to avoid circular imports."""
    from optimizer.bayesian_opt import suggest_next_composition

    return suggest_next_composition(target_phase, observations, random_state=random_state)
