"""
router.py
Map each task type to the tiers that can do it, then pick the cheapest model in
those tiers whose context window fits the request. The question it encodes:
what is the minimum capability that meets the quality bar for this task?
"""
from cost import Model, request_cost

# Allowed tiers per task. Start from the cheapest tier you believe is enough,
# then let the substitution gate (substitute.py) confirm it on your own data.
TASK_TIERS: dict[str, tuple[int, ...]] = {
    "routing": (3,),
    "classification": (2, 3),
    "extraction": (2, 3),
    "formatting": (3,),
    "generation": (1, 2),
    "reasoning": (1,),
}


class NoModelFits(Exception):
    pass


def choose_model(task: str, models: list[Model], input_tokens: int, output_tokens: int) -> Model:
    if task not in TASK_TIERS:
        raise KeyError(f"unknown task type: {task!r}")
    candidates = [m for m in models
                  if m.tier in TASK_TIERS[task] and m.context_window >= input_tokens + output_tokens]
    if not candidates:
        raise NoModelFits(f"no model in tiers {TASK_TIERS[task]} fits {input_tokens + output_tokens} tokens")
    return min(candidates, key=lambda m: request_cost(m, input_tokens, output_tokens))