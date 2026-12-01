"""
evals.py
Part 2 extension of Part 1's basic_eval.py: JSONL case loader, per-category
pass rates, baseline comparison, and an optional judge-based scorer.

Requirements: openai>=1.0.0 (only needed without --stub)
Run:
    python evals.py --stub --save-baseline baseline.json
    python evals.py --stub --prompt v2 --baseline baseline.json
    python evals.py --baseline baseline.json          (real model, needs OPENAI_API_KEY)
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from stub_model import stub_call_model, stub_judge

CASES_PATH = Path(__file__).parent / "cases.jsonl"
MODEL = "gpt-4o-mini"
MIN_PASS_RATE = 0.9
MAX_CATEGORY_DROP = 0.0

PROMPTS = {
    "v1": "You are a helpful assistant. Answer concisely.",
    "v2": "You are a helpful assistant. Answer in as few words as possible.",
}

ModelFn = Callable[[str, str], str]


@dataclass
class EvalCase:
    id: str
    category: str
    input: str
    expected_keyword: str
    description: str


def load_cases(path: Path = CASES_PATH) -> list[EvalCase]:
    cases = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cases.append(EvalCase(**json.loads(line)))
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"{path.name}:{line_no}: bad eval case ({exc})") from exc
    return cases


def openai_call_model(system_prompt: str, user_input: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()


def score(response: str, expected_keyword: str) -> bool:
    """Keyword-presence scorer, same as Part 1."""
    return expected_keyword.lower() in response.lower()


JUDGE_TEMPLATE = (
    "Rate the RESPONSE from 1 (wrong) to 5 (fully correct) for whether it explains "
    "the concept named in EXPECTED. Reply with the digit only.\n"
    "EXPECTED: {expected}\n"
    "RESPONSE: {response}"
)


def judge_score(response: str, expected: str, judge: Callable[[str], str]) -> int:
    """Quality scorer: ask a judge for 1-5. Use for relative comparison, not absolute quality."""
    raw = judge(JUDGE_TEMPLATE.format(expected=expected, response=response.replace("\n", " ")))
    digits = [c for c in raw if c in "12345"]
    if not digits:
        raise ValueError(f"judge returned no 1-5 score: {raw!r}")
    return int(digits[0])


def openai_judge(prompt: str) -> str:
    return openai_call_model("You are a strict grader.", prompt)


def run_suite(cases: list[EvalCase], call_model: ModelFn, system_prompt: str) -> dict:
    results = []
    for case in cases:
        response = call_model(system_prompt, case.input)
        results.append({"id": case.id, "category": case.category,
                        "passed": score(response, case.expected_keyword), "response": response})
    return {"results": results, "pass_rates": pass_rates(results)}


def pass_rates(results: list[dict]) -> dict[str, float]:
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["passed"])
        by_cat["overall"].append(r["passed"])
    return {cat: sum(v) / len(v) for cat, v in sorted(by_cat.items())}


def compare_to_baseline(current: dict[str, float], baseline: dict[str, float]) -> list[str]:
    """Return a list of regression messages. Empty list means no regression."""
    problems = []
    if current.get("overall", 0.0) < MIN_PASS_RATE:
        problems.append(f"overall {current.get('overall', 0.0):.0%} is below the {MIN_PASS_RATE:.0%} minimum")
    for cat, base_rate in baseline.items():
        drop = base_rate - current.get(cat, 0.0)
        if drop > MAX_CATEGORY_DROP:
            problems.append(f"{cat}: {base_rate:.0%} -> {current.get(cat, 0.0):.0%}")
    return problems


def print_report(suite: dict) -> None:
    for r in suite["results"]:
        print(f"[{'PASS' if r['passed'] else 'FAIL'}] {r['category']}/{r['id']}")
        if not r["passed"]:
            print(f"       Got: {r['response'][:100]}")
    print("\nPass rate by category:")
    for cat, rate in suite["pass_rates"].items():
        print(f"  {cat:<16}{rate:>5.0%}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stub", action="store_true", help="use the deterministic stub, no API key")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="v1")
    parser.add_argument("--save-baseline", metavar="FILE")
    parser.add_argument("--baseline", metavar="FILE")
    args = parser.parse_args(argv)

    call_model = stub_call_model if args.stub else openai_call_model
    print(f"Model: {'STUB (deterministic, not a real model)' if args.stub else MODEL}  prompt: {args.prompt}")
    suite = run_suite(load_cases(), call_model, PROMPTS[args.prompt])
    print_report(suite)

    if args.save_baseline:
        Path(args.save_baseline).write_text(json.dumps(suite["pass_rates"], indent=2), encoding="utf-8")
        print(f"\nBaseline saved to {args.save_baseline}")
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        problems = compare_to_baseline(suite["pass_rates"], baseline)
        if problems:
            print("\nREGRESSION. Do not ship this change:")
            for p in problems:
                print(f"  - {p}")
            return 1
        print("\nNo regression against baseline. Safe to proceed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
