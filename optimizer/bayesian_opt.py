"""
Bayesian optimization in composition space for HEA inverse design.
Uses active element subspace per phase; evaluates candidates via predict_phase (descriptors).
"""
import json
from pathlib import Path

import numpy as np
from skopt import gp_minimize
from skopt.space import Real

ROOT = Path(__file__).resolve().parent.parent
ACTIVE_ELEMENTS_PATH = ROOT / "data/processed/active_elements.json"


def load_active_elements(phase: str) -> list:
    with open(ACTIVE_ELEMENTS_PATH) as f:
        ae = json.load(f)
    if phase not in ae:
        raise ValueError(f"Unknown target phase: {phase}. Known: {list(ae.keys())}")
    return ae[phase]


def _project_to_simplex(x: np.ndarray, min_frac: float = 0.01) -> np.ndarray:
    """
    Convert a raw BO vector to a valid composition (normalized array).
    Clips to [0, 0.5], zeros out below min_frac, renormalizes.
    """
    x = np.clip(x, 0.0, 0.5)
    x[x < min_frac] = 0.0
    total = x.sum()
    if total <= 0:
        x = np.ones_like(x) / len(x)
    else:
        x = x / total
    return x


def run_bayesian_optimization(
    target_phase: str,
    observations: list,
    n_calls: int = 20,
    random_state: int = 42,
) -> dict:
    """
    Run BO to suggest the next composition to evaluate.
    observations: list of {"composition": dict, "score": float} with score = 1 - P(target_phase).
    Returns: composition dict {element: fraction}.
    """
    from agent.tools import predict_phase

    elements = load_active_elements(target_phase)
    n_dims = len(elements)

    space = [Real(0.0, 0.5, name=el) for el in elements]

    x0, y0 = [], []
    for obs in observations:
        comp = obs["composition"]
        vec = np.array([comp.get(el, 0.0) for el in elements], dtype=float)
        # Project into space bounds [0, 0.5] so skopt does not raise "points not within bounds"
        vec_proj = _project_to_simplex(vec)
        vec_proj = np.clip(vec_proj, 0.0, 0.5)  # ensure within bounds after renormalization
        x0.append(vec_proj.tolist())
        y0.append(obs["score"])

    def objective(params):
        x = np.array(params, dtype=float)
        x_proj = _project_to_simplex(x)
        comp_dict = {
            el: float(x_proj[i])
            for i, el in enumerate(elements)
            if x_proj[i] > 0.005
        }
        if not comp_dict:
            return 1.0
        try:
            result = predict_phase(comp_dict)
            p_target = result.get(target_phase, 0.0)
            return 1.0 - float(p_target)
        except Exception:
            return 1.0

    result = gp_minimize(
        objective,
        space,
        n_calls=n_calls,
        x0=x0 if x0 else None,
        y0=y0 if y0 else None,
        random_state=random_state,
        noise=1e-10,
        acq_func="EI",
    )

    best_x = _project_to_simplex(np.array(result.x))
    best_comp = {
        el: float(best_x[i])
        for i, el in enumerate(elements)
        if best_x[i] > 0.005
    }
    return best_comp


def suggest_next_composition(
    target_phase: str,
    observations: list,
    random_state: int = 42,
) -> dict:
    """
    Tool wrapper for the agent.
    Input: target_phase (str), observations (list of dicts with 'composition' and 'score'),
           optional random_state for BO reproducibility/variation per run.
    Output: composition dict.
    """
    return run_bayesian_optimization(
        target_phase, observations, n_calls=20, random_state=random_state
    )
