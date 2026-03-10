#!/usr/bin/env python
"""
Stage 1 data preparation: filter to 4 target phases, stratified 70/10/20 split,
lock test set, save train/val, build active_elements.json.
Run from hea_inverse_agent/ with: conda activate ip && python run_stage1_data_prep.py
"""
import json
from pathlib import Path

import pandas as pd
import pymatgen.core as mg
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
RAW_CSV = ROOT / "data/raw/hea_cleaned_5677.csv"
PROCESSED_DIR = ROOT / "data/processed"
HELD_OUT_DIR = ROOT / "data/held_out"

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


def main():
    # Task 1.1 — Load and filter
    df = pd.read_csv(RAW_CSV)
    print(f"Loaded: {df.shape}")
    df = df[df["Phase"].isin(TARGET_PHASES)].copy()
    df = df.reset_index(drop=True)
    print(f"After phase filter: {df.shape}")
    print(df["Phase"].value_counts())

    # Task 1.2 — Stratified train/val/test split
    X = df[DESCRIPTOR_COLS]
    y = df["Phase"]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.125, random_state=42, stratify=y_temp
    )

    HELD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    test_df = X_test.copy()
    test_df["Phase"] = y_test.values
    test_df.to_csv(HELD_OUT_DIR / "test_set.csv", index=False)
    print(f"Test set locked: {test_df.shape} → data/held_out/test_set.csv")

    train_df = X_train.copy()
    train_df["Phase"] = y_train.values
    val_df = X_val.copy()
    val_df["Phase"] = y_val.values
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False)

    print(f"Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")
    print("Class balance in train:")
    print(y_train.value_counts())

    # Task 1.5 — Active elements per target phase
    active_elements = {}
    for phase in TARGET_PHASES:
        phase_df = df[df["Phase"] == phase]
        elem_fracs = {}
        for _, row in phase_df.iterrows():
            try:
                comp = mg.Composition(row["Alloy"])
                for el in comp.elements:
                    sym = el.symbol
                    frac = comp.get_atomic_fraction(sym)
                    elem_fracs.setdefault(sym, []).append(frac)
            except Exception:
                continue
        mean_fracs = {el: sum(v) / len(v) for el, v in elem_fracs.items()}
        active = sorted(
            [el for el, mf in mean_fracs.items() if mf > 0.01],
            key=lambda el: -mean_fracs[el],
        )
        active_elements[phase] = active
        print(f"{phase}: {len(active)} active elements: {active[:10]}...")

    with open(PROCESSED_DIR / "active_elements.json", "w") as f:
        json.dump(active_elements, f, indent=2)
    print("Saved to data/processed/active_elements.json")


if __name__ == "__main__":
    main()
