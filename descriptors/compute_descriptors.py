"""
Converts a composition dict {element: fraction} into the 13 surrogate features.
All formulas replicate Dataset_preparation.ipynb exactly.

Lookup tables loaded once at import for performance.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── Paths (relative to project root) ─────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
_ELEM_PATH = _ROOT / "data/raw/elemental_propertieses.csv"
_ENTH_PATH = _ROOT / "data/raw/Enthalpy_mix.csv"

# ── Load lookup tables once ───────────────────────────────────────────────────
_elem_df = pd.read_csv(_ELEM_PATH).set_index("symbol")
_BASE_ATTRS = [
    "VEC",
    "Pauling_EN",
    "Melting_point_K",
    "DFT_LDA_Etot",
    "outer_shell_electrons",
    "no_of_valence_electrons",
    "Atomic_radius_calculated",
    "Atomic_weight",
]
_elem_attrs = _elem_df[_BASE_ATTRS].apply(pd.to_numeric, errors="coerce")

_enth_df = pd.read_csv(_ENTH_PATH).set_index("symbol")
if "H" in _enth_df.columns:
    _enth_df = _enth_df.drop("H", axis=1)

# ── Output column order (must match surrogate training order) ─────────────────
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


def compute_descriptors(composition: dict) -> dict:
    """
    Input:  {element_symbol: atomic_fraction, ...}  — fractions need not sum to 1
            (will be renormalized internally)
    Output: dict with keys = DESCRIPTOR_COLS, values = float

    Raises ValueError if any element is not in the lookup table.
    """
    # Normalize fractions
    total = sum(composition.values())
    if total <= 0:
        raise ValueError("Composition fractions sum to zero.")
    comp = {el: frac / total for el, frac in composition.items() if frac > 0}

    # Validate elements
    for el in comp:
        if el not in _elem_attrs.index:
            raise ValueError(
                f"Element '{el}' not found in elemental_propertieses.csv"
            )

    symbols = list(comp.keys())
    fracs = np.array([comp[el] for el in symbols])
    n_el = len(symbols)

    # ── 1-8: Weighted averages ────────────────────────────────────────────────
    result = {}
    for attr in _BASE_ATTRS:
        vals = np.array([float(_elem_attrs.loc[el, attr]) for el in symbols])
        result[attr] = float(np.dot(vals, fracs))

    # ── 9: Pauling_EN_div = sqrt(sum_i x_i * (EN_i - EN_avg)^2) ─────────────
    EN_avg = result["Pauling_EN"]
    EN_vals = np.array(
        [float(_elem_attrs.loc[el, "Pauling_EN"]) for el in symbols]
    )
    result["Pauling_EN_div"] = float(
        np.sqrt(np.dot(fracs, (EN_vals - EN_avg) ** 2))
    )

    # ── 10: entropy = -R * sum_i x_i * ln(x_i) ───────────────────────────────
    result["entropy"] = float(-8.314 * np.dot(fracs, np.log(fracs)))

    # ── 11: Atomic_radius_calculated_dif ─────────────────────────────────────
    #   = sqrt(sum_i x_i * (1 - r_i / r_avg)^2) * 100
    r_avg = result["Atomic_radius_calculated"]
    r_vals = np.array(
        [
            float(_elem_attrs.loc[el, "Atomic_radius_calculated"])
            for el in symbols
        ]
    )
    result["Atomic_radius_calculated_dif"] = float(
        np.sqrt(np.dot(fracs, (1.0 - r_vals / r_avg) ** 2)) * 100
    )

    # ── 12: Enthalpy = 2 * sum_{i!=j} H_ij * x_i * x_j ──────────────────────
    agg = 0.0
    missing_pairs = []
    for i, k in enumerate(symbols):
        for j, n in enumerate(symbols):
            if k == n:
                continue
            if k in _enth_df.index and n in _enth_df.columns:
                agg += float(_enth_df.loc[k, n]) * fracs[i] * fracs[j]
            else:
                missing_pairs.append((k, n))
    if missing_pairs:
        import warnings

        warnings.warn(
            f"Missing enthalpy pairs (set to 0): {set(missing_pairs)}"
        )
    result["Enthalpy"] = float(2 * agg)

    # ── 13: E_per_el = DFT_LDA_Etot / num_elements ───────────────────────────
    result["E_per_el"] = result["DFT_LDA_Etot"] / n_el

    # Return in canonical column order
    return {col: result[col] for col in DESCRIPTOR_COLS}


def composition_to_array(composition: dict) -> np.ndarray:
    """Returns descriptor values as a numpy array in DESCRIPTOR_COLS order."""
    d = compute_descriptors(composition)
    return np.array([d[col] for col in DESCRIPTOR_COLS])
