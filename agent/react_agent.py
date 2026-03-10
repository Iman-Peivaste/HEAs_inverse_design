"""
ReAct agent for HEA inverse design.
LLM backend: Google Gemini (GOOGLE_API_KEY) or Moonshot/Kimi (MOONSHOT_API_KEY).
See docs/04_react_agent.md and .env.template for configuration.
"""
import json
import os
import sys
import uuid
import warnings
from datetime import datetime
from pathlib import Path

# Avoid LangSmith warning when no LANGCHAIN_API_KEY is set (we log to logs/ ourselves)
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Default model ids (override with env: GEMINI_MODEL, MOONSHOT_MODEL)
DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
DEFAULT_MOONSHOT_MODEL = "kimi-k2-turbo-preview"


def get_llm(
    provider: str = None,
    model_name: str = None,
    temperature: float = 0.0,
):
    """
    Build the LLM from environment.
    - GOOGLE_API_KEY → Google Gemini (model from GEMINI_MODEL or default gemini-3-flash-preview)
    - MOONSHOT_API_KEY → Moonshot/Kimi (model from MOONSHOT_MODEL or default kimi-k2-turbo-preview)
    - LLM_PROVIDER: "google" | "moonshot" to force one when both keys are set.
    - temperature: 0.0 = deterministic; use 0.2–0.6 for run diversification.
    """
    provider = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower()
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    moonshot_key = os.getenv("MOONSHOT_API_KEY", "").strip()

    if not provider and google_key and moonshot_key:
        provider = "google"
    if not provider and google_key:
        provider = "google"
    if not provider and moonshot_key:
        provider = "moonshot"
    if not provider:
        raise ValueError(
            "Set GOOGLE_API_KEY or MOONSHOT_API_KEY (and optionally LLM_PROVIDER=google|moonshot). "
            "See .env.template and docs/04_react_agent.md."
        )

    if provider == "google":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            raise ImportError(
                "Install langchain-google-genai for Gemini: pip install langchain-google-genai"
            )
        model = model_name or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=google_key,
            temperature=temperature,
        )
    if provider == "moonshot":
        from langchain_openai import ChatOpenAI

        model = model_name or os.getenv("MOONSHOT_MODEL", DEFAULT_MOONSHOT_MODEL)
        return ChatOpenAI(
            model=model,
            openai_api_key=moonshot_key,
            openai_api_base=os.getenv(
                "MOONSHOT_API_BASE", "https://api.moonshot.ai/v1"
            ),
            temperature=temperature,
        )
    raise ValueError(
        f"LLM_PROVIDER must be 'google' or 'moonshot', got: {provider}"
    )


def _make_tools(seed: int = None):
    from agent.tools import (
        predict_phase,
        suggest_next_composition_tool,
        validate_composition,
    )

    def _suggest_tool_func(x: str) -> str:
        d = json.loads(x)
        if seed is not None:
            d.setdefault("random_state", seed)
        return json.dumps(suggest_next_composition_tool(**d))

    return [
        Tool(
            name="validate_composition",
            func=lambda x: json.dumps(validate_composition(json.loads(x))),
            description=(
                "Check if a composition is physically valid. "
                "Input: JSON string like '{\"Co\": 0.2, \"Cr\": 0.2, ...}'. "
                "Fractions should sum to 1.0. Output: validity report."
            ),
        ),
        Tool(
            name="predict_phase",
            func=lambda x: json.dumps(predict_phase(json.loads(x))),
            description=(
                "Predict phase probabilities for a composition using the ML surrogate. "
                "Input: JSON string like '{\"Co\": 0.2, \"Cr\": 0.2, ...}'. "
                "Output: {phase: probability, predicted_phase: str}."
            ),
        ),
        Tool(
            name="suggest_next_composition",
            func=_suggest_tool_func,
            description=(
                "Use Bayesian optimization to suggest the next composition to evaluate. "
                "Input: JSON with 'target_phase' (str) and 'observations' "
                "(list of {composition: dict, score: float} where score = 1 - P(target)). "
                "Output: suggested composition JSON."
            ),
        ),
    ]


def run_agent(
    target_phase: str,
    model_name: str = None,
    provider: str = None,
    max_steps: int = 25,
    run_id: str = None,
    seed: int = None,
    log_subdir: str = None,
    metadata: dict = None,
) -> dict:
    """
    Run one ReAct agent session for a given target phase.
    model_name: override env model (e.g. gemini-3-flash-preview or Moonshot model id).
    provider: "google" | "moonshot" to force backend when both keys are set.
    seed: if None, a random seed is used for standalone runs; otherwise used for temperature,
          BO random_state, and seed-hint index (ensures run independence).
    Returns dict with all steps, final compositions, and metadata.
    """
    import random as _random

    if seed is None:
        seed = _random.randint(0, 2**31 - 1)
    temperature = 0.2 + 0.1 * (seed % 5)  # 0.2, 0.3, 0.4, 0.5, 0.6

    if run_id is None:
        run_id = f"{target_phase.replace('+', '_')}_{uuid.uuid4().hex[:8]}"

    llm = get_llm(provider=provider, model_name=model_name, temperature=temperature)
    used_model = getattr(llm, "model", str(llm))

    resolved_provider = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower()
    log = {
        "run_id": run_id,
        "target_phase": target_phase,
        "provider": resolved_provider or None,
        "model": used_model,
        "seed": seed,
        "temperature": temperature,
        "start_time": datetime.now().isoformat(),
        "steps": [],
        "final_compositions": [],
        "total_steps": 0,
    }
    if metadata:
        for k, v in metadata.items():
            if k not in log:
                log[k] = v

    tools = _make_tools(seed=seed)

    from agent.prompts import SYSTEM_PROMPT, PHASE_SEED_HINTS

    try:
        from langchain import hub

        prompt = hub.pull("hwchase17/react")
    except Exception:
        from langchain.prompts import PromptTemplate

        prompt = PromptTemplate.from_template(
            SYSTEM_PROMPT + "\n\n{tools}\n\nQuestion: {input}\n\n{agent_scratchpad}"
        )

    agent = create_react_agent(llm, tools, prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        max_iterations=max_steps,
        verbose=True,
        return_intermediate_steps=True,
        handle_parsing_errors=True,
    )

    seed_hints = PHASE_SEED_HINTS.get(target_phase, PHASE_SEED_HINTS["FCC"])
    hint = seed_hints[seed % len(seed_hints)]
    query = (
        f"Find at least 5 HEA compositions that are highly likely to form the "
        f"{target_phase} phase (P({target_phase}) > 0.80). "
        f"Use your domain knowledge and the available tools. "
        f"Hint for your starting point: {hint} "
        f"Report the final list of compositions with their phase probabilities."
    )

    result = executor.invoke({"input": query})

    for i, (action, observation) in enumerate(
        result.get("intermediate_steps", [])
    ):
        log["steps"].append({
            "step": i + 1,
            "action": action.tool,
            "input": action.tool_input,
            "observation": observation,
            "log": getattr(action, "log", ""),
        })

    log["total_steps"] = len(log["steps"])
    log["output"] = result.get("output", "")
    log["end_time"] = datetime.now().isoformat()

    if log_subdir:
        save_dir = LOG_DIR / log_subdir
        save_dir.mkdir(parents=True, exist_ok=True)
    else:
        save_dir = LOG_DIR
    log_path = save_dir / f"{run_id}.json"
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Run saved to {log_path}")

    return log
