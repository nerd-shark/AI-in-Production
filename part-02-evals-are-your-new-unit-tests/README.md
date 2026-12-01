# Part 2: Evals Are Your New Unit Tests

Extends Part 1's `basic_eval.py` with a JSONL case loader, per-category pass rates, a baseline-comparison gate, and a judge-based scorer.

| File | Purpose |
|------|---------|
| `cases.jsonl` | Eval cases (id, category, input, expected keyword), including messy and adversarial inputs |
| `evals.py` | Loader, scorers, suite runner, baseline comparison, CLI |
| `stub_model.py` | Deterministic stand-in for the model and judge (no API key) |
| `test_evals.py` | pytest suite for the harness |

## Run

```
pip install -r requirements.txt
python evals.py --stub --save-baseline baseline.json
python evals.py --stub --prompt v2 --baseline baseline.json
python -m pytest -v
```

Drop `--stub` and set `OPENAI_API_KEY` to run against `gpt-4o-mini`.

## Stub caveat

`--stub` uses canned answers and deliberately degrades under the `v2` prompt so the regression gate has something to catch. It proves the harness works. It says nothing about how a real model behaves.
