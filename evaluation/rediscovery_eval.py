"""
Stage 5.2: Rediscovery evaluation. Compare Agent vs Random vs Pure BO.
Proposals with P(target) > 0.80; rediscovery = fraction within L2 threshold T of test set (same phase).
"""
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from descriptors.compute_descriptors import DESCRIPTOR_COLS, compute_descriptors

DESCRIPTOR_COLS_LIST = list(DESCRIPTOR_COLS)


def get_scaled_descriptor(composition: dict, scaler) -> np.ndarray:
    desc = compute_descriptors(composition)
    x = np.array([[desc[col] for col in DESCRIPTOR_COLS_LIST]], dtype=float)
    return scaler.transform(x)[0]


def load_test_set_scaled_by_phase(scaler_path: Path, test_path: Path):
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    test = pd.read_csv(test_path)
    by_phase = {}
    for phase in test["Phase"].unique():
        subset = test[test["Phase"] == phase][DESCRIPTOR_COLS_LIST].values
        by_phase[phase] = scaler.transform(subset)
    return scaler, by_phase


def rediscovery_rate(
    proposals: list,
    scaler,
    test_scaled_by_phase: dict,
    thresholds: dict,
    target_phase: str,
) -> float:
    """Fraction of proposals within threshold T of any test set sample (same phase)."""
    if not proposals:
        return 0.0
    test_scaled = test_scaled_by_phase.get(target_phase)
    if test_scaled is None or len(test_scaled) == 0:
        return 0.0
    T = thresholds.get(target_phase, 0.5)
    hits = 0
    for comp in proposals:
        try:
            vec = get_scaled_descriptor(comp, scaler)
            dists = np.linalg.norm(test_scaled - vec, axis=1)
            if dists.min() < T:
                hits += 1
        except Exception:
            continue
    return hits / len(proposals)


def run_random_baseline(
    target_phase: str,
    n_compositions: int,
    n_elements_range=(4, 7),
    max_calls: int = None,
) -> tuple:
    """Sample random HEA compositions; return (list of comps with P(target)>0.80, total_calls)."""
    from agent.tools import predict_phase

    with open(ROOT / "data/processed/active_elements.json") as f:
        active = json.load(f)[target_phase][:20]
    hits = []
    total_calls = 0
    max_calls = max_calls or n_compositions * 5
    while total_calls < max_calls and len(hits) < n_compositions * 2:
        n_el = random.randint(*n_elements_range)
        chosen = list(np.random.choice(active, min(n_el, len(active)), replace=False))
        if len(chosen) < 4:
            continue
        fracs = np.random.dirichlet(np.ones(len(chosen)))
        comp = {el: float(f) for el, f in zip(chosen, fracs)}
        try:
            result = predict_phase(comp)
            total_calls += 1
            if result.get(target_phase, 0) > 0.80:
                hits.append(comp)
        except Exception:
            total_calls += 1
    return hits, total_calls


def run_bo_baseline(
    target_phase: str,
    n_iterations: int = 10,
    n_calls_per_iter: int = 15,
    random_state: int = None,
) -> tuple:
    """
    Run pure BO baseline (no LLM).
    Strategy: run ONE long gp_minimize campaign with n_iterations * n_calls_per_iter
    total calls, collecting all evaluated compositions.
    Returns (list of comps with P(target)>0.80, total_calls).
    """
    from agent.tools import predict_phase
    from optimizer.bayesian_opt import load_active_elements, _project_to_simplex
    from skopt import gp_minimize
    from skopt.space import Real

    elements = load_active_elements(target_phase)
    space = [Real(0.0, 0.5, name=el) for el in elements]

    total_calls = n_iterations * n_calls_per_iter
    rng = random_state if random_state is not None else 42

    hits = []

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
            if p_target > 0.80:
                hits.append(comp_dict)
            return 1.0 - float(p_target)
        except Exception:
            return 1.0

    gp_minimize(
        objective,
        space,
        n_calls=total_calls,
        random_state=rng,
        noise=1e-10,
        acq_func="EI",
        n_initial_points=min(20, total_calls // 3),
    )

    return hits, total_calls


def extract_agent_proposals_from_log(log_path: Path, target_phase: str, p_min: float = 0.80) -> list:
    """From an agent log file, return list of compositions that had P(target_phase) > p_min."""
    with open(log_path) as f:
        log = json.load(f)
    proposals = []
    for step in log.get("steps", []):
        if step.get("action") != "predict_phase":
            continue
        try:
            obs = step.get("observation")
            if isinstance(obs, str):
                try:
                    obs = json.loads(obs)
                except json.JSONDecodeError:
                    continue
            if not isinstance(obs, dict) or obs.get(target_phase, 0) <= p_min:
                continue
            inp = step.get("input")
            if isinstance(inp, str):
                try:
                    inp = json.loads(inp)
                except json.JSONDecodeError:
                    continue
            if isinstance(inp, dict) and inp:
                proposals.append(inp)
        except Exception:
            continue
    return proposals


def count_surrogate_calls(log_path: Path) -> int:
    """Count surrogate calls (predict_phase actions) in one agent run log."""
    with open(log_path) as f:
        log = json.load(f)
    return sum(
        1 for step in log.get("steps", []) if step.get("action") == "predict_phase"
    )


def run_experiment(
    phases=None,
    n_runs_per_method: int = 5,
    agent_max_steps: int = 15,
    random_n_compositions: int = 20,
    random_max_calls: int = 100,
    bo_n_iterations: int = 10,
    bo_n_calls: int = 15,
    out_path: Path = None,
    run_agent_runs: bool = True,
):
    """Run agent/random/BO for each phase; compute rediscovery rates; save results.json."""
    from agent.react_agent import run_agent

    phases = phases or ["FCC", "BCC", "BCC+FCC"]
    out_path = out_path or ROOT / "evaluation/results.json"
    scaler_path = ROOT / "surrogate/models/scaler.pkl"
    test_path = ROOT / "data/held_out/test_set.csv"
    thresholds_path = ROOT / "data/processed/similarity_thresholds.json"

    with open(thresholds_path) as f:
        thresholds = json.load(f)
    scaler, test_scaled_by_phase = load_test_set_scaled_by_phase(scaler_path, test_path)

    results = {
        "agent": {p: [] for p in phases},
        "random": {p: [] for p in phases},
        "bo": {p: [] for p in phases},
        "surrogate_calls": {
            "agent": {p: [] for p in phases},
            "bo": {p: [] for p in phases},
            "random": {p: [] for p in phases},
        },
    }

    for phase in phases:
        print(f"\n--- {phase} ---")
        # Agent: use existing logs if present, else run new runs
        log_pattern = str(ROOT / "logs" / f"{phase.replace('+', '_')}*.json")
        import glob
        agent_logs = glob.glob(log_pattern)
        # Filter by target_phase inside JSON so BCC doesn't pick up BCC_FCC logs
        agent_logs_filtered = []
        for lf in agent_logs:
            try:
                with open(lf) as f:
                    meta = json.load(f)
                if meta.get("target_phase") == phase:
                    agent_logs_filtered.append(lf)
            except Exception:
                pass
        agent_logs = agent_logs_filtered
        if run_agent_runs and len(agent_logs) < n_runs_per_method:
            for seed in range(n_runs_per_method - len(agent_logs)):
                run_agent(
                    target_phase=phase,
                    max_steps=agent_max_steps,
                    run_id=None,
                    seed=seed,
                )
            agent_logs = glob.glob(log_pattern)
        agent_logs = agent_logs[: n_runs_per_method]
        for log_file in agent_logs:
            proposals = extract_agent_proposals_from_log(Path(log_file), phase)
            rate = rediscovery_rate(proposals, scaler, test_scaled_by_phase, thresholds, phase)
            results["agent"][phase].append(rate)
            results["surrogate_calls"]["agent"][phase].append(
                count_surrogate_calls(Path(log_file))
            )
        if results["agent"][phase]:
            print(f"  Agent: mean rate = {np.mean(results['agent'][phase]):.4f} (n={len(results['agent'][phase])})")
            agent_calls = results["surrogate_calls"]["agent"][phase]
            print(
                f"  Agent surrogate calls: mean={np.mean(agent_calls):.1f}, "
                f"std={np.std(agent_calls, ddof=1) if len(agent_calls) > 1 else 0.0:.1f}, "
                f"range=[{min(agent_calls)}, {max(agent_calls)}]"
            )

        # Random
        for _ in range(n_runs_per_method):
            hits, calls = run_random_baseline(phase, random_n_compositions, max_calls=random_max_calls)
            rate = rediscovery_rate(hits, scaler, test_scaled_by_phase, thresholds, phase)
            results["random"][phase].append(rate)
            results["surrogate_calls"]["random"][phase].append(calls)
        print(f"  Random: mean rate = {np.mean(results['random'][phase]):.4f}")

        # BO
        for seed in range(n_runs_per_method):
            hits, calls = run_bo_baseline(
                phase,
                n_iterations=bo_n_iterations,
                n_calls_per_iter=bo_n_calls,
                random_state=42 + seed * 100,
            )
            rate = rediscovery_rate(hits, scaler, test_scaled_by_phase, thresholds, phase)
            results["bo"][phase].append(rate)
            results["surrogate_calls"]["bo"][phase].append(calls)
        print(f"  BO: mean rate = {np.mean(results['bo'][phase]):.4f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")
    from evaluation.analysis import run_full_analysis
    run_full_analysis(out_path)
    # Publication requirement: minimum 5 runs per method per phase for credible mean ± std
    min_runs = 5
    for method in ["agent", "random", "bo"]:
        for phase in phases:
            n = len(results.get(method, {}).get(phase, []))
            if n > 0 and n < min_runs:
                print(
                    f"\n*** WARNING: {method}/{phase} has n={n} runs. "
                    f"For publication, run with --n-runs {min_runs} (and without --no-agent if agent runs needed). ***"
                )
    return results


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-runs", type=int, default=5, help="Runs per method per phase")
    p.add_argument("--no-agent", action="store_true", help="Skip agent runs (use existing logs only)")
    p.add_argument("--quick", action="store_true", help="2 runs, fewer iterations (faster CI)")
    p.add_argument("--smoke", action="store_true", help="1 run per method, minimal iters (fast sanity check)")
    args = p.parse_args()
    if args.smoke:
        n_runs, bo_iters, bo_calls, random_calls = 1, 2, 10, 15
    else:
        n_runs = 2 if args.quick else args.n_runs
        bo_iters, bo_calls, random_calls = (3, 10, 30) if args.quick else (10, 15, 100)
    run_experiment(
        n_runs_per_method=n_runs,
        run_agent_runs=not args.no_agent,
        bo_n_iterations=bo_iters,
        bo_n_calls=bo_calls,
        random_max_calls=random_calls,
    )
