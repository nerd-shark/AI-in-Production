# AI Engineering in Production: Companion Code

Runnable code for the Medium series **AI Engineering in Production** by Daniel Stauffer. The series covers what happens after an AI feature ships: evals, observability, prompt change management, model selection, LLM cost control, drift, incident response, and vendor risk.

Each article has its own directory. The code is small on purpose: enough to show the pattern from the article and run it on your machine, not a framework.

## Parts

| Part | Article | Code |
|------|---------|------|
| 1 | [You Shipped an AI Feature. Now What?](https://levelup.gitconnected.com/ai-in-production-the-four-failure-modes-nobody-warned-you-about-ae4a59593511) | [`part-01-you-shipped-now-what/`](part-01-you-shipped-now-what/): non-determinism demo, cost surprise calculator, a first eval script |
| 2 | [Evals Are Your New Unit Tests](https://the-architect-ds.medium.com/llm-evaluation-why-evals-are-your-new-unit-tests-in-production-ef3c3f63e6a7) | [`part-02-evals-are-your-new-unit-tests/`](part-02-evals-are-your-new-unit-tests/): JSONL eval cases, per-category pass rates, baseline regression gate, judge-based scorer |
| 3 | [Observability for Non-Deterministic Systems](https://medium.com/gitconnected/llm-observability-monitoring-systems-that-fail-without-errors-75b45f7db1c1) | [`part-03-observability-nondeterministic-systems/`](part-03-observability-nondeterministic-systems/): structured request logs, pipeline spans, sampling policy, quality alerts, silent-degradation demo |
| 4 | [Prompt Versioning and Change Management](https://the-architect-ds.medium.com/prompt-versioning-treat-every-prompt-change-like-a-code-deploy-1dc7200484e2) | [`part-04-prompt-versioning-change-management/`](part-04-prompt-versioning-change-management/): immutable prompt registry, active pointer with rollback, bundle fingerprint, eval gate before promotion |
| 5 | [Stop Overpaying for LLMs: Route Each Task to the Cheapest Model](https://the-architect-ds.medium.com/stop-overpaying-for-llms-route-each-task-to-the-cheapest-model-7cef8763dbad) | [`part-05-right-model-right-task-right-price/`](part-05-right-model-right-task-right-price/): pricing table and cost calculator, task-to-tier router, model substitution gate, staged rollout buckets |

Later parts are added as the articles publish.

## Running the code

Python 3.11 or newer.

```
cd part-02-evals-are-your-new-unit-tests
pip install -r requirements.txt
python evals.py --stub
python -m pytest -v
```

Scripts that call a model read `OPENAI_API_KEY` from the environment. Where a part ships a `--stub` mode, it runs with canned, deterministic answers and needs no key. Stub runs prove the harness works; they say nothing about how a real model behaves. Each part's README has its own run instructions and caveats.

## Repository layout

- `main` holds the code for every published or ready-to-publish part.
- One directory per part, named `part-NN-<article-slug>`.
- Never commit API keys. Use environment variables.
