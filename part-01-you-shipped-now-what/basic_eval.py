"""
basic_eval.py

A minimal eval loop: inputs, expected outputs, a scorer, a pass/fail report.
The simplest version of the thing Part 2 goes deep on.

The point here is not the eval logic — it's that this structure needs to exist.
Most teams don't have it. They find out what their AI gets wrong from users.

Requirements: openai>=1.0.0
Run: python basic_eval.py
"""

import os
from dataclasses import dataclass
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

SYSTEM_PROMPT = "You are a helpful assistant. Answer concisely."


@dataclass
class EvalCase:
    input: str
    expected_keyword: str  # The response must contain this keyword to pass
    description: str


# A small set of test cases for a hypothetical "explain this error" feature.
# In production, you'd have hundreds of these, generated from real user queries.
EVAL_CASES = [
    EvalCase(
        input="What does a 429 HTTP error mean?",
        expected_keyword="rate limit",
        description="429 rate limit explanation",
    ),
    EvalCase(
        input="What does a 503 HTTP error mean?",
        expected_keyword="unavailable",
        description="503 service unavailable explanation",
    ),
    EvalCase(
        input="What does a 404 HTTP error mean?",
        expected_keyword="not found",
        description="404 not found explanation",
    ),
    EvalCase(
        input="What is a null pointer exception?",
        expected_keyword="null",
        description="null pointer exception explanation",
    ),
    EvalCase(
        input="What does 'connection refused' mean?",
        expected_keyword="connect",
        description="connection refused explanation",
    ),
]


def call_model(user_input: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_input},
        ],
        temperature=0.0,  # Zero temperature for eval runs — reduces variance across runs
    )
    return response.choices[0].message.content.strip()


def score(response: str, expected_keyword: str) -> bool:
    """Keyword-presence scorer. Simple but enough to catch regressions."""
    return expected_keyword.lower() in response.lower()


def run_evals() -> None:
    print(f"Running {len(EVAL_CASES)} eval cases...\n")
    passed = 0
    failed = 0

    for case in EVAL_CASES:
        response = call_model(case.input)
        result = score(response, case.expected_keyword)
        status = "PASS" if result else "FAIL"

        if result:
            passed += 1
        else:
            failed += 1

        print(f"[{status}] {case.description}")
        if not result:
            print(f"       Input:    {case.input}")
            print(f"       Expected keyword: {case.expected_keyword!r}")
            print(f"       Got:      {response[:120]}...")
        print()

    total = passed + failed
    print(f"Results: {passed}/{total} passed ({100 * passed / total:.0f}%)")

    if failed > 0:
        print(f"\n{failed} case(s) failed. Do not ship this prompt change.")
    else:
        print("\nAll cases passed. Safe to proceed.")


if __name__ == "__main__":
    run_evals()
