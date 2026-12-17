"""
stub_model.py
Deterministic stand-ins for three model tiers, so the demo and tests run with no
API key. These are NOT real models. Each stub "knows" which task types it can
handle and answers those with the expected keyword; for everything else it
returns "I am not sure." The capability table is an assumption written to give
the gate something to catch. Measure real models on your own cases instead.
"""
from substitute import load_cases

CAPABILITY: dict[str, set[str]] = {
    "frontier-large": {"routing", "classification", "extraction", "formatting", "reasoning"},
    "mid-small": {"routing", "classification", "extraction", "formatting"},
    "small-fast": {"routing", "classification", "formatting"},
}


def make_stub(model_name: str):
    by_input = {c["input"]: c for c in load_cases()}
    can_do = CAPABILITY[model_name]

    def call(user_input: str) -> str:
        case = by_input.get(user_input)
        if case is not None and case["task"] in can_do:
            return f"Answer: {case['expected_keyword']}"
        return "I am not sure."

    return call