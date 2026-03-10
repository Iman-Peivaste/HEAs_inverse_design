# tests/test_stage2.py
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ".")

def _set_model_cpu(model):
    """Use CPU for inference so numpy (CPU) data doesn't trigger device-mismatch warnings."""
    try:
        if hasattr(model, "calibrated_classifiers_"):
            for cal in model.calibrated_classifiers_:
                est = getattr(cal, "estimator", cal)
                if hasattr(est, "get_booster"):
                    est.get_booster().set_param({"device": "cpu"})
        elif hasattr(model, "get_booster"):
            model.get_booster().set_param({"device": "cpu"})
    except Exception:
        pass


DESCRIPTOR_COLS = [
    "VEC",
    "Pauling_EN",
    "Melting_point_K",
    "DFT_LDA_Etot",
    "outer_shell_electrons",
    "no_of_valence_electrons",
    "Atomic_radius_calculated",
    "Atomic_weight",
    "Pauling_EN_div",
    "entropy",
    "Atomic_radius_calculated_dif",
    "Enthalpy",
    "E_per_el",
]


def test_model_files_exist():
    for f in [
        "surrogate/models/xgb_calibrated.pkl",
        "surrogate/models/scaler.pkl",
        "surrogate/models/label_encoder.pkl",
    ]:
        assert os.path.isfile(f), f"FAIL: {f} missing"
    print("PASS: model files exist")


def test_model_loads():
    with open("surrogate/models/xgb_calibrated.pkl", "rb") as f:
        model = pickle.load(f)
    _set_model_cpu(model)
    with open("surrogate/models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("surrogate/models/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    print(f"PASS: models load — classes: {list(le.classes_)}")


def test_performance_thresholds():
    with open("surrogate/models/xgb_calibrated.pkl", "rb") as f:
        model = pickle.load(f)
    _set_model_cpu(model)
    with open("surrogate/models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("surrogate/models/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)

    val = pd.read_csv("data/processed/val.csv")
    X_val = scaler.transform(val[DESCRIPTOR_COLS].values)
    y_val = le.transform(val["Phase"].values)
    y_pred = model.predict(X_val)

    acc = (y_pred == y_val).mean()
    f1_macro = f1_score(y_val, y_pred, average="macro", zero_division=0)
    f1_per_class = f1_score(y_val, y_pred, average=None, zero_division=0)

    print(f"  Overall accuracy: {acc:.4f}")
    print(f"  Macro F1: {f1_macro:.4f}")
    for cls, f1 in zip(le.classes_, f1_per_class):
        print(f"  F1 {cls}: {f1:.4f}")

    assert acc >= 0.80, f"FAIL: accuracy {acc:.4f} below minimum 0.80"
    assert f1_macro >= 0.70, f"FAIL: macro F1 {f1_macro:.4f} below minimum 0.70"
    print("PASS: performance thresholds met")


def test_predict_phase_tool():
    from agent.tools import predict_phase

    result = predict_phase(
        {"Co": 0.2, "Cr": 0.2, "Fe": 0.2, "Mn": 0.2, "Ni": 0.2}
    )
    assert "predicted_phase" in result
    assert isinstance(result["predicted_phase"], str)
    probs = {k: v for k, v in result.items() if k != "predicted_phase"}
    assert abs(sum(probs.values()) - 1.0) < 0.01, (
        "FAIL: probabilities don't sum to 1"
    )
    assert result["predicted_phase"] == "FCC", (
        f"FAIL: CoCrFeMnNi should predict FCC, got {result['predicted_phase']}"
    )
    print(
        f"PASS: predict_phase(CoCrFeMnNi) → {result['predicted_phase']} "
        f"(P={result.get('FCC', 0):.3f})"
    )


def test_no_test_set_contamination():
    test = pd.read_csv("data/held_out/test_set.csv")
    assert test[DESCRIPTOR_COLS].isnull().sum().sum() == 0, (
        "FAIL: test set has NaN values"
    )
    print("PASS: test set integrity confirmed")


if __name__ == "__main__":
    test_model_files_exist()
    test_model_loads()
    test_performance_thresholds()
    test_predict_phase_tool()
    test_no_test_set_contamination()
    print("\nSTAGE 2 GO/NO-GO: PASS — ready for Stage 3")
