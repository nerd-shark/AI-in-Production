import json

import pytest

import evals
from stub_model import stub_call_model, stub_judge


def test_load_cases_reads_jsonl():
    cases = evals.load_cases()
    assert len(cases) == 8
    assert {c.category for c in cases} == {"http-errors", "runtime-errors", "messy-input", "adversarial"}


def test_load_cases_rejects_bad_line(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        evals.load_cases(bad)


def test_score_is_case_insensitive():
    assert evals.score("You hit a Rate Limit", "rate limit")
    assert not evals.score("Too many requests", "rate limit")


def test_v1_prompt_passes_everything_with_stub():
    suite = evals.run_suite(evals.load_cases(), stub_call_model, evals.PROMPTS["v1"])
    assert suite["pass_rates"]["overall"] == 1.0


def test_v2_prompt_regresses_and_baseline_catches_it():
    cases = evals.load_cases()
    base = evals.run_suite(cases, stub_call_model, evals.PROMPTS["v1"])["pass_rates"]
    new = evals.run_suite(cases, stub_call_model, evals.PROMPTS["v2"])["pass_rates"]
    problems = evals.compare_to_baseline(new, base)
    assert problems
    assert any(p.startswith("http-errors") for p in problems)


def test_compare_passes_when_unchanged():
    rates = {"overall": 1.0, "a": 1.0}
    assert evals.compare_to_baseline(rates, rates) == []


def test_judge_score_parses_digit():
    assert evals.judge_score("rate limit hit", "rate limit", stub_judge) == 5
    assert evals.judge_score("Too many requests.", "rate limit", stub_judge) == 2


def test_judge_score_rejects_garbage():
    with pytest.raises(ValueError):
        evals.judge_score("x", "y", lambda prompt: "great answer")


def test_main_exit_codes(tmp_path, capsys):
    baseline = tmp_path / "b.json"
    assert evals.main(["--stub", "--save-baseline", str(baseline)]) == 0
    assert json.loads(baseline.read_text())["overall"] == 1.0
    assert evals.main(["--stub", "--baseline", str(baseline)]) == 0
    assert evals.main(["--stub", "--prompt", "v2", "--baseline", str(baseline)]) == 1
