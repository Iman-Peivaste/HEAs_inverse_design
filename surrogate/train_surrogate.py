#!/usr/bin/env python
"""
Stage 2: Train XGBoost surrogate on 13 descriptors.
- ADASYN on train only; StandardScaler fit on (resampled) train only.
- Default: fixed XGBoost (eta=0.16); tree_method=hist for fast CPU (no GPU needed).
- Set USE_GPU=1 to use GPU (requires XGBoost built with CUDA).
- Set DO_XGB_SEARCH=1 for RandomizedSearchCV.
- CalibratedClassifierCV (isotonic) for probabilities.
Run from hea_inverse_agent/: conda activate ip && python surrogate/train_surrogate.py
"""
import os
import pickle
from pathlib import Path

import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import ADASYN
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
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


def _xgb_device_config():
    """XGBoost 2.0+: tree_method='hist' always; device='cuda' if USE_GPU=1 else 'cpu'."""
    use_gpu = os.environ.get("USE_GPU", "").strip() == "1"
    if use_gpu:
        print("Using tree_method=hist, device=cuda (GPU). Requires XGBoost built with CUDA.")
        return "hist", "cuda"
    print("Using tree_method=hist, device=cpu. Set USE_GPU=1 for GPU.")
    return "hist", "cpu"


def main():
    tree_method, device = _xgb_device_config()
    train = pd.read_csv(ROOT / "data/processed/train.csv")
    val = pd.read_csv(ROOT / "data/processed/val.csv")

    X_train_raw = train[DESCRIPTOR_COLS].values
    y_train_raw = train["Phase"].values
    X_val = val[DESCRIPTOR_COLS].values
    y_val = val["Phase"].values

    le = LabelEncoder()
    le.fit(list(set(y_train_raw) | set(y_val)))
    y_train_enc = le.transform(y_train_raw)
    y_val_enc = le.transform(y_val)

    # ADASYN on train only
    try:
        X_train_res, y_train_res = ADASYN(random_state=42).fit_resample(
            X_train_raw, y_train_enc
        )
        print(f"ADASYN: {len(y_train_raw)} → {len(y_train_res)} samples")
    except Exception as e:
        print(f"ADASYN failed ({e}), falling back to SMOTE")
        from imblearn.over_sampling import SMOTE

        X_train_res, y_train_res = SMOTE(random_state=42).fit_resample(
            X_train_raw, y_train_enc
        )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_val_scaled = scaler.transform(X_val)

    models_dir = ROOT / "surrogate/models"
    models_dir.mkdir(parents=True, exist_ok=True)
    with open(models_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(models_dir / "label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    print("Scaler and LabelEncoder saved.")

    # Default: fixed XGBoost (eta=0.16 from prior work). Set DO_XGB_SEARCH=1 for hyperparameter search.
    if os.environ.get("DO_XGB_SEARCH", "").strip() == "1":
        param_dist = {
            "n_estimators": [200, 400, 600],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.10, 0.16, 0.20],
            "subsample": [0.8, 0.9],
            "colsample_bytree": [0.8, 0.9],
            "min_child_weight": [1, 3],
        }
        base_xgb = xgb.XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
            tree_method=tree_method,
            device=device,
        )
        search = RandomizedSearchCV(
            base_xgb,
            param_dist,
            n_iter=15,
            cv=3,
            scoring="f1_macro",
            random_state=42,
            verbose=1,
        )
        search.fit(X_train_scaled, y_train_res)
        best_xgb = search.best_estimator_
        print(f"Best params: {search.best_params_}")
    else:
        # Fixed config from prior work: eta=0.16 (learning_rate), no search
        best_xgb = xgb.XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
            tree_method=tree_method,
            device=device,
            learning_rate=0.16,  # eta in prior XGBoost setup
            n_estimators=300,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
        )
        best_xgb.fit(X_train_scaled, y_train_res)
        print("Using fixed XGBoost (eta=0.16). Set DO_XGB_SEARCH=1 for RandomizedSearchCV.")
    print(
        f"Val accuracy (uncalibrated): {best_xgb.score(X_val_scaled, y_val_enc):.4f}"
    )

    calibrated_model = CalibratedClassifierCV(
        best_xgb, method="isotonic", cv=3
    )
    calibrated_model.fit(X_train_scaled, y_train_res)

    val_acc_cal = (calibrated_model.predict(X_val_scaled) == y_val_enc).mean()
    val_acc_raw = best_xgb.score(X_val_scaled, y_val_enc)
    print(f"Val accuracy — raw: {val_acc_raw:.4f}, calibrated: {val_acc_cal:.4f}")

    if val_acc_cal >= val_acc_raw - 0.01:
        final_model = calibrated_model
        print("Using CALIBRATED model (required for reliable agent probabilities)")
    else:
        final_model = best_xgb
        print(
            "WARNING: Calibration degraded accuracy >1%. Using uncalibrated. Note in docs."
        )

    with open(models_dir / "xgb_calibrated.pkl", "wb") as f:
        pickle.dump(final_model, f)
    print("Model saved to surrogate/models/xgb_calibrated.pkl")

    y_pred = final_model.predict(X_val_scaled)
    print("\nClassification Report (validation set):")
    print(
        classification_report(
            y_val_enc, y_pred, target_names=le.classes_, zero_division=0
        )
    )
    print("Confusion Matrix:")
    print(confusion_matrix(y_val_enc, y_pred))


if __name__ == "__main__":
    main()
