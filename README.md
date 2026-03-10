# HEA Inverse Design Agent

ReAct-style LLM agent for inverse design of High-Entropy Alloys: given a target phase (FCC, BCC, BCC+FCC), discover compositions likely to form that phase. The agent uses a calibrated XGBoost surrogate (13 mixture-rule descriptors) and three tools: **validate composition**, **predict phase**, and **suggest next composition** (Bayesian optimisation).

Associated publication: *From Phase Prediction to Phase Design: A ReAct Agent Framework for High-Entropy Alloy Discovery*.

---

## Setup

```bash
conda activate ip
pip install -r requirements.txt
cp .env.template .env
# Edit .env: set GOOGLE_API_KEY and/or MOONSHOT_API_KEY (see docs/04_react_agent.md in main repo)
```

## Data

Place the following files in `data/raw/` (see `data/raw/README.md` for sources):

- `hea_cleaned_5677.csv` — cleaned HEA dataset (composition, phase labels)
- `elemental_propertieses.csv` — elemental properties for descriptors
- `Enthalpy_mix.csv` — mixing enthalpy lookup

Then run data preparation:

```bash
python run_stage1_data_prep.py
```

This creates `data/processed/train.csv`, `val.csv`, `data/processed/active_elements.json`, and `data/held_out/test_set.csv`.

## Run order

1. **Data prep:** `python run_stage1_data_prep.py`
2. **Train surrogate (optional):** `python surrogate/train_surrogate.py` — or use the provided `surrogate/models/` artifacts.
3. **Compute thresholds:** `python main.py thresholds`
4. **Run agent + evaluation:** `python main.py stage5 --smoke` (minimal run), or `python main.py stage5` for full evaluation. To run a single agent session: `python run_agent_once.py FCC`
5. **Evaluation (using existing logs):** `python main.py stage5 --no-agent` to compute rediscovery rates from logs in `logs/`.

## Verify setup

```bash
python tests/test_stage0.py   # Requires raw data in data/raw/
python tests/test_stage1.py    # Requires data prep (step 1) completed
```

---

## Code availability

The code for the ReAct agent, XGBoost surrogate training, and rediscovery evaluation is available in this repository.

## Data availability

Processed datasets and evaluation results can be reproduced using the scripts in this repository and the raw data from the source cited in `data/raw/README.md`. Evaluation outputs and run logs are written to `evaluation/results.json` and `logs/` respectively.
