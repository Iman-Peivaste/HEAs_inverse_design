# tests/test_stage1.py
import json
import os
import sys

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ".")


def test_splits_exist():
    for f in [
        "data/processed/train.csv",
        "data/processed/val.csv",
        "data/held_out/test_set.csv",
    ]:
        assert os.path.isfile(f), f"FAIL: {f} missing"
    print("PASS: split files exist")


def test_split_sizes():
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/val.csv")
    test = pd.read_csv("data/held_out/test_set.csv")
    total = len(train) + len(val) + len(test)
    assert 0.68 <= len(train) / total <= 0.72, (
        f"FAIL: train ratio off: {len(train)/total:.2f}"
    )
    assert 0.08 <= len(val) / total <= 0.12, (
        f"FAIL: val ratio off: {len(val)/total:.2f}"
    )
    assert 0.18 <= len(test) / total <= 0.22, (
        f"FAIL: test ratio off: {len(test)/total:.2f}"
    )
    print(f"PASS: split sizes — train={len(train)}, val={len(val)}, test={len(test)}")


def test_no_phase_leakage():
    test = pd.read_csv("data/held_out/test_set.csv")
    valid = {"FCC", "BCC", "BCC+FCC", "BCC+IM"}
    actual = set(test["Phase"].unique())
    assert actual.issubset(valid), (
        f"FAIL: unexpected phases in test set: {actual - valid}"
    )
    print("PASS: test set contains only target phases")


def test_descriptor_columns():
    COLS = [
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
        "Phase",
    ]
    for split in [
        "data/processed/train.csv",
        "data/processed/val.csv",
        "data/held_out/test_set.csv",
    ]:
        df = pd.read_csv(split)
        for col in COLS:
            assert col in df.columns, f"FAIL: column '{col}' missing in {split}"
    print("PASS: all descriptor columns present in all splits")


def test_compute_descriptors_import():
    from descriptors.compute_descriptors import DESCRIPTOR_COLS, compute_descriptors

    result = compute_descriptors(
        {"Co": 0.2, "Cr": 0.2, "Fe": 0.2, "Mn": 0.2, "Ni": 0.2}
    )
    assert len(result) == 13, (
        f"FAIL: expected 13 descriptors, got {len(result)}"
    )
    assert all(
        isinstance(v, float) for v in result.values()
    ), "FAIL: non-float descriptor"
    assert 7.5 < result["VEC"] < 8.5, (
        f"FAIL: VEC for CoCrFeMnNi should be ~8, got {result['VEC']}"
    )
    print(f"PASS: compute_descriptors() returns 13 features, VEC={result['VEC']:.3f}")


def test_active_elements_file():
    assert os.path.isfile(
        "data/processed/active_elements.json"
    ), "FAIL: active_elements.json missing"
    with open("data/processed/active_elements.json") as f:
        ae = json.load(f)
    for phase in ["FCC", "BCC", "BCC+FCC", "BCC+IM"]:
        assert phase in ae, (
            f"FAIL: phase '{phase}' missing from active_elements.json"
        )
        assert len(ae[phase]) >= 5, (
            f"FAIL: too few active elements for {phase}"
        )
    print("PASS: active_elements.json is valid")


if __name__ == "__main__":
    test_splits_exist()
    test_split_sizes()
    test_no_phase_leakage()
    test_descriptor_columns()
    test_compute_descriptors_import()
    test_active_elements_file()
    print("\nSTAGE 1 GO/NO-GO: PASS — ready for Stage 2")
