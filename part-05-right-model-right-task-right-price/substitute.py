"""
substitute.py
The gate for swapping the model behind a task: run the same cases on the current
model and the candidate, block the swap if the candidate loses more than an
agreed quality delta, then roll out in stages with a stable per-request bucket.
Same shape as Part 4's prompt gate, with the model as the thing that changes.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

CASES_PATH = Path(__file__).parent / "cases.jsonl"
MAX_DROP = 0.05  # the "no more than 5% regression" example from the article; set your own on purpose
ROLLOUT_STAGES = (0.10, 0.50, 1.00)

ModelFn = Callable[[str], str]  # user_input -> response


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def pass_rate(call_model: ModelFn, cases: list[dict]) -> float:
    if not cases:
        raise ValueError("no cases for this task; a gate with no evidence cannot pass")
    hits = sum(c["expected_keyword"].lower() in call_model(c["input"]).lower() for c in cases)
    return hits / len(cases)


@dataclass(frozen=True)
class SubstitutionResult:
    task: str
    passed: bool
    current: float
    candidate: float
    cases: int


def check(task: str, current: ModelFn, candidate: ModelFn, cases: list[dict],
          max_drop: float = MAX_DROP) -> SubstitutionResult:
    task_cases = [c for c in cases if c["task"] == task]
    cur, cand = pass_rate(current, task_cases), pass_rate(candidate, task_cases)
    return SubstitutionResult(task, cur - cand <= max_drop, cur, cand, len(task_cases))


def in_rollout(request_id: str, fraction: float) -> bool:
    """Stable bucketing: the same request ID always lands on the same side."""
    bucket = int(hashlib.sha256(request_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return bucket < fraction