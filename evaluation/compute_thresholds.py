"""
Stage 5.1: Compute similarity thresholds T per phase. For each phase:
  intra_nn = median NN distance from test samples to training samples of the SAME phase
  inter_nn = median NN distance from test samples to training samples of a DIFFERENT phase
  T = intra_nn + 0.5 * (inter_nn - intra_nn), then max(T, 0.1).
A proposal "rediscovers" a test composition if its L2 to nearest test sample (same phase) < T.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances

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

TARGET_PHASES = ["FCC", "BCC", "BCC+FCC", "BCC+IM"]


def compute_thresholds(
    train_path: Path = None,
    test_path: Path = None,
    scaler_path: Path = None,
    out_path: Path = None,
    alpha: float = 0.5,
    phases: list = None,
) -> dict:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    train_path = train_path or ROOT / "data/processed/train.csv"
    test_path = test_path or ROOT / "data/held_out/test_set.csv"
    scaler_path = scaler_path or ROOT / "surrogate/models/scaler.pkl"
    if out_path is None:
        write_output = False
        out_path = ROOT / "data/processed/similarity_thresholds.json"
    else:
        write_output = True
    phases = phases or TARGET_PHASES

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    thresholds = {}

    for phase in phases:
        train_same = train[train["Phase"] == phase][DESCRIPTOR_COLS].values
        train_other = train[train["Phase"] != phase][DESCRIPTOR_COLS].values
        test_phase = test[test["Phase"] == phase][DESCRIPTOR_COLS].values

        if len(train_same) < 5 or len(test_phase) < 5:
            thresholds[phase] = 0.5
            print(f"{phase}: T = 0.5 (fallback)")
            continue

        test_scaled = scaler.transform(test_phase)
        train_same_scaled = scaler.transform(train_same)
        train_other_scaled = scaler.transform(train_other)

        # Intra-class: test to nearest same-phase training sample
        dists_same = pairwise_distances(
            test_scaled, train_same_scaled, metric="euclidean"
        )
        intra_nn = float(np.median(dists_same.min(axis=1)))

        # Inter-class: test to nearest different-phase training sample
        dists_other = pairwise_distances(
            test_scaled, train_other_scaled, metric="euclidean"
        )
        inter_nn = float(np.median(dists_other.min(axis=1)))

        # Threshold interpolation between intra and inter distances.
        t = intra_nn + alpha * (inter_nn - intra_nn)
        t = max(t, 0.1)

        thresholds[phase] = round(t, 4)
        print(
            f"{phase}: T = {t:.4f}  (alpha={alpha:.2f}, intra_nn={intra_nn:.4f}, inter_nn={inter_nn:.4f})"
        )

    if write_output:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(thresholds, f, indent=2)
        print(f"\nThresholds saved to {out_path}")
    return thresholds


if __name__ == "__main__":
    compute_thresholds()
