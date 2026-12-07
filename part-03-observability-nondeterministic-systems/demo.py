"""
demo.py
Replays 1,200 requests through a stubbed model that starts giving wrong answers
to 15% of requests after request 600. The status codes, latency and error rate
stay clean the whole time. Only the sampled quality score notices.

Run:
    python demo.py --stub
    python demo.py --stub --log demo-logs.jsonl
"""
import argparse
import sys
from pathlib import Path

from observability import (JsonlSink, ListSink, Sampler, TeeSink, Tracer, build_stats, check_alerts,
                           instrumented_call)
from stub_model import SNAPSHOT, StubModel

QUESTIONS = [
    ("What does a 429 HTTP error mean?", "rate limit"),
    ("What does a 503 HTTP error mean?", "unavailable"),
    ("What does a 404 HTTP error mean?", "not found"),
    ("What is a null pointer exception?", "null"),
    ("What does 'connection refused' mean?", "connect"),
]
SYSTEM_PROMPT = "You are a helpful assistant. Answer concisely."
TEMPLATE_ID, TEMPLATE_VERSION = "support-answer", "v3"
TOTAL_REQUESTS, DEGRADE_AFTER, BUCKET = 1200, 600, 200


def score(response: str, expected_keyword: str) -> float:
    """Keyword scorer, same idea as Part 2. Swap in a judge for anything less mechanical."""
    return 1.0 if expected_keyword.lower() in response.lower() else 0.0


def retrieve(question: str) -> list[str]:
    """Stand-in for a retrieval step. Real systems log doc IDs and similarity scores here."""
    return ["kb-http-errors", "kb-runtime-errors"]


def run_traffic(sink, seed: int = 7) -> list[tuple[dict, str, float]]:
    """Returns (log record, sample reason, score) for every scored request, in order."""
    model = StubModel(seed=seed, degrade_after=DEGRADE_AFTER)
    sampler, tracer = Sampler(base_rate=0.2, floor_rate=0.05), Tracer(sink)
    scored = []
    for n in range(1, TOTAL_REQUESTS + 1):
        question, keyword = QUESTIONS[n % len(QUESTIONS)]
        trace_id = f"t{n:05d}"
        with tracer.span(trace_id, "retrieve") as attrs:
            attrs["doc_ids"] = retrieve(question)
        with tracer.span(trace_id, "model"):
            result, record = instrumented_call(
                model, sink, system_prompt=SYSTEM_PROMPT, user_input=question, feature="support-bot",
                session_id=f"s{n % 40}", template_id=TEMPLATE_ID, template_version=TEMPLATE_VERSION,
                request_no=n, trace_id=trace_id)
        reason = sampler.decide(record)
        if reason:
            scored.append((n, reason, score(result.text, keyword)))
    return scored


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stub", action="store_true", required=True,
                        help="use the deterministic stub (the only mode this demo ships)")
    parser.add_argument("--log", metavar="FILE", help="also write JSONL logs to FILE")
    args = parser.parse_args(argv)

    mem = ListSink()
    sink = mem
    if args.log:
        Path(args.log).write_text("", encoding="utf-8")
        sink = TeeSink(mem, JsonlSink(args.log))
    scored = run_traffic(sink)
    requests = [r for r in mem.records if r["kind"] == "request"]

    print(f"Model: STUB ({SNAPSHOT}), degrades after request {DEGRADE_AFTER}\n")
    print(f"{'window':<12}{'errors':>8}{'p95 s':>8}{'scored':>8}{'quality':>9}  alerts")
    base = None
    for start in range(0, TOTAL_REQUESTS, BUCKET):
        lo, hi = start + 1, start + BUCKET
        recs = [r for r in requests if lo <= r["request_no"] <= hi]
        scores = [(reason, s) for n, reason, s in scored if lo <= n <= hi]
        stats = build_stats(recs, scores)
        base = base or stats
        alerts = check_alerts(base, stats, {SNAPSHOT}) if stats is not base else []
        quality = f"{stats.quality:.2f}" if stats.quality is not None else "n/a"
        print(f"{lo:>4}-{hi:<7}{stats.error_rate:>8.1%}{stats.p95_total_s:>8.2f}{stats.scored:>8}{quality:>9}  "
              f"{'; '.join(alerts) or '-'}")
    spans = [r for r in mem.records if r["kind"] == "span"]
    print(f"\nLogged {len(requests)} request records and {len(spans)} spans. No prompt text stored.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
