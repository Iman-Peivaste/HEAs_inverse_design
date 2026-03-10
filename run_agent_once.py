#!/usr/bin/env python
"""
Run one ReAct agent session for a target phase (FCC, BCC, or BCC+FCC).
Usage: python run_agent_once.py FCC
Requires: GOOGLE_API_KEY or MOONSHOT_API_KEY in .env; surrogate models in surrogate/models/
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.react_agent import run_agent

VALID_PHASES = ["FCC", "BCC", "BCC+FCC"]


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in VALID_PHASES:
        print(f"Usage: python run_agent_once.py <{'|'.join(VALID_PHASES)}>")
        sys.exit(1)
    target_phase = sys.argv[1]
    print(f"Running agent for target phase: {target_phase}")
    log = run_agent(target_phase=target_phase, max_steps=15, seed=42)
    print(f"Steps: {log['total_steps']}; log saved to logs/")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
