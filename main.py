#!/usr/bin/env python
"""
HEA Inverse Design Agent — main entry points (release bundle).
Usage:
  python main.py              # print usage
  python main.py thresholds   # compute similarity thresholds (requires data prep)
  python main.py stage5       # run rediscovery evaluation (agent + BO + random)
  python main.py stage5 --no-agent   # eval from existing logs only
  python main.py stage5 --smoke      # minimal runs for sanity check
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description="HEA Inverse Design Agent")
    p.add_argument(
        "command",
        nargs="?",
        default=None,
        choices=["stage5", "thresholds"],
        help="stage5 = rediscovery evaluation; thresholds = compute similarity thresholds T per phase",
    )
    p.add_argument("--no-agent", action="store_true", help="Use existing agent logs only (no new LLM calls)")
    p.add_argument("--quick", action="store_true", help="Fewer runs per method")
    p.add_argument("--smoke", action="store_true", help="Minimal runs for sanity check")
    args = p.parse_args()

    if args.command is None:
        p.print_help()
        print("\nSingle agent run: python run_agent_once.py <FCC|BCC|BCC+FCC>")
        return 0

    if args.command == "thresholds":
        from evaluation.compute_thresholds import compute_thresholds
        compute_thresholds()
        return 0

    if args.command == "stage5":
        sys.path.insert(0, str(ROOT))
        from evaluation.rediscovery_eval import run_experiment
        n_runs = 1 if args.smoke else (2 if args.quick else 5)
        bo_iters = 2 if args.smoke else (3 if args.quick else 10)
        bo_calls = 10 if args.smoke else (10 if args.quick else 15)
        random_calls = 15 if args.smoke else (30 if args.quick else 100)
        run_experiment(
            n_runs_per_method=n_runs,
            run_agent_runs=not args.no_agent,
            bo_n_iterations=bo_iters,
            bo_n_calls=bo_calls,
            random_max_calls=random_calls,
        )
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
