# Part 3: Observability for Non-Deterministic Systems

A small, standard-library-only version of the AI observability pieces from the article: structured request logs, pipeline spans, a sampling policy for quality scoring, dashboard roll-ups, and the four alerts. The demo replays traffic where a model quietly starts answering 15% of requests wrongly. Status codes, latency and error rate stay clean. Only the sampled quality score catches it.

| File | Purpose |
|------|---------|
| `records.py` | `ModelResult` (what a call returns) and `LogRecord` (what we log: model snapshot, tokens, TTFT, finish reason, template ID and version, input hash, no prompt text) |
| `observability.py` | `instrumented_call`, `Tracer`, `Sampler` (triggered, stratified, random), `build_stats`, `check_alerts` |
| `stub_model.py` | Deterministic stand-in model that degrades silently after a chosen request |
| `demo.py` | Replays 1,200 requests and prints a per-window dashboard with alerts |
| `test_observability.py` | pytest suite |

## Run

```
pip install -r requirements.txt
python demo.py --stub
python demo.py --stub --log demo-logs.jsonl
python -m pytest -v
```

Python 3.11 or newer.

## Caveats

- **Stub only.** `demo.py` has no live-model mode and needs no API key. To instrument a real client, write a function with the signature `(system_prompt, user_input) -> ModelResult` that fills the fields from the provider's response (usage, finish reason, exact model snapshot) and pass it to `instrumented_call`.
- Token counts in the stub are word count times 1.3, not a tokenizer.
- The quality scorer is a keyword check, as in Part 2. A real system would use the Part 2 judge or human review on the sampled traffic.
- Triggered samples (truncated, refused, malformed, errored) are scored but kept out of the quality average, because they are chosen for looking bad.
- Thresholds (10% quality drop, 3x tokens, refusal floor of 5%) and the sampling rates are starting points I picked, not industry norms. With roughly 40 scored samples per window the quality number moves by several points on noise alone, so the demo's drop is larger than the 15% injected.
- `Tracer` mimics the shape of an OpenTelemetry span but does not use the OpenTelemetry SDK.
