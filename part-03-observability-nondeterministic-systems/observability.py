"""
observability.py
Part 3: the pieces of AI observability the article describes.

  instrumented_call  structured log of every model call (no prompt text)
  Tracer             spans for each step of a multi-step pipeline
  Sampler            which requests get quality-scored (random, triggered, stratified)
  build_stats        roll a window of records and scores into dashboard numbers
  check_alerts       the four alerts: quality drop, token spike, refusals, version drift

Standard library only. The thresholds are starting points, not industry norms.
"""
import hashlib
import json
import random
import time
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

from records import LogRecord, ModelResult

QUALITY_DROP = 0.10      # alert when rolling quality falls this far (relative) below baseline
TOKEN_SPIKE = 3.0        # alert when tokens per request exceed this multiple of baseline
REFUSAL_FLOOR = 0.05     # never alert on refusal rate below this
REFUSAL_MULTIPLE = 3.0   # ...and alert when it exceeds this multiple of baseline
MIN_SCORED = 20          # do not alert on quality from fewer scored samples than this

REFUSAL_MARKERS = ("i can't help", "i cannot help", "i can't assist", "i cannot assist")

ModelFn = Callable[[str, str], ModelResult]


class JsonlSink:
    def __init__(self, path: Path):
        self.path = Path(path)

    def write(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


class ListSink:
    def __init__(self):
        self.records: list[dict] = []

    def write(self, record: dict) -> None:
        self.records.append(record)


class TeeSink:
    def __init__(self, *sinks):
        self.sinks = sinks

    def write(self, record: dict) -> None:
        for sink in self.sinks:
            sink.write(record)


def looks_like_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def is_malformed_json(text: str) -> bool:
    try:
        json.loads(text)
        return False
    except json.JSONDecodeError:
        return True


def instrumented_call(call_model: ModelFn, sink, *, system_prompt: str, user_input: str,
                      feature: str, session_id: str, template_id: str, template_version: str,
                      request_no: int, trace_id: Optional[str] = None, experiment: Optional[str] = None,
                      expect_json: bool = False) -> tuple[Optional[ModelResult], LogRecord]:
    """Call the model, write one LogRecord, return both. Errors are logged, then re-raised."""
    trace_id = trace_id or uuid.uuid4().hex[:16]
    base = dict(kind="request", trace_id=trace_id, request_no=request_no, feature=feature,
                session_id=session_id, template_id=template_id, template_version=template_version,
                experiment=experiment, input_sha=hashlib.sha256(user_input.encode()).hexdigest()[:12])
    try:
        result = call_model(system_prompt, user_input)
    except Exception as exc:
        record = LogRecord(**base, model=None, input_tokens=0, output_tokens=0, ttft_s=0.0, total_s=0.0,
                           finish_reason=None, refused=False, malformed=False,
                           error=f"{type(exc).__name__}: {exc}")
        sink.write(asdict(record))
        raise
    record = LogRecord(**base, model=result.model, input_tokens=result.input_tokens,
                       output_tokens=result.output_tokens, ttft_s=result.ttft_s, total_s=result.total_s,
                       finish_reason=result.finish_reason, refused=looks_like_refusal(result.text),
                       malformed=expect_json and is_malformed_json(result.text), error=None)
    sink.write(asdict(record))
    return result, record


class Tracer:
    """Minimal span recorder. Same idea as an OpenTelemetry span, without the dependency."""

    def __init__(self, sink):
        self.sink = sink

    @contextmanager
    def span(self, trace_id: str, name: str, **attrs):
        start = time.perf_counter()
        status = "ok"
        try:
            yield attrs
        except Exception:
            status = "error"
            raise
        finally:
            self.sink.write({"kind": "span", "trace_id": trace_id, "name": name, "status": status,
                             "duration_s": round(time.perf_counter() - start, 6), "attrs": attrs})


class Sampler:
    """Decide which requests get a quality score.

    triggered   always scored: truncated, refused, malformed, or errored outputs
    stratified  each feature is kept at or above floor_rate of its own traffic
    random      base_rate of everything else
    """

    def __init__(self, base_rate: float = 0.05, floor_rate: float = 0.02, seed: int = 11):
        self.base_rate = base_rate
        self.floor_rate = floor_rate
        self._rng = random.Random(seed)
        self._seen: Counter = Counter()
        self._sampled: Counter = Counter()

    def decide(self, record: LogRecord) -> Optional[str]:
        self._seen[record.feature] += 1
        reason = self._reason(record)
        if reason:
            self._sampled[record.feature] += 1
        return reason

    def _reason(self, record: LogRecord) -> Optional[str]:
        if record.finish_reason == "length" or record.refused or record.malformed or record.error:
            return "triggered"
        if self._sampled[record.feature] < self.floor_rate * self._seen[record.feature]:
            return "stratified"
        if self._rng.random() < self.base_rate:
            return "random"
        return None


@dataclass
class WindowStats:
    requests: int
    error_rate: float
    p95_total_s: float
    tokens_per_request: float
    refusal_rate: float
    models: frozenset
    scored: int
    quality: Optional[float]


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


def build_stats(records: list[dict], scores: list[tuple[str, float]]) -> WindowStats:
    """scores holds (sample_reason, score). Quality uses only unbiased samples.

    Triggered samples are picked because they look bad, so mixing them into the
    average would pull quality down for reasons unrelated to model drift.
    """
    n = len(records)
    unbiased = [s for reason, s in scores if reason != "triggered"]
    return WindowStats(
        requests=n,
        error_rate=sum(1 for r in records if r["error"]) / n if n else 0.0,
        p95_total_s=_p95([r["total_s"] for r in records if not r["error"]]),
        tokens_per_request=sum(r["input_tokens"] + r["output_tokens"] for r in records) / n if n else 0.0,
        refusal_rate=sum(1 for r in records if r["refused"]) / n if n else 0.0,
        models=frozenset(r["model"] for r in records if r["model"]),
        scored=len(unbiased),
        quality=sum(unbiased) / len(unbiased) if unbiased else None,
    )


def check_alerts(base: WindowStats, cur: WindowStats, expected_models: set[str]) -> list[str]:
    alerts = []
    if base.quality and cur.quality is not None and cur.scored >= MIN_SCORED:
        drop = (base.quality - cur.quality) / base.quality
        if drop > QUALITY_DROP:
            alerts.append(f"quality {base.quality:.2f} -> {cur.quality:.2f} ({drop:.0%} drop, n={cur.scored})")
    if base.tokens_per_request and cur.tokens_per_request > TOKEN_SPIKE * base.tokens_per_request:
        alerts.append(f"tokens/request {base.tokens_per_request:.0f} -> {cur.tokens_per_request:.0f}")
    if cur.refusal_rate > max(REFUSAL_FLOOR, REFUSAL_MULTIPLE * base.refusal_rate):
        alerts.append(f"refusal rate {base.refusal_rate:.1%} -> {cur.refusal_rate:.1%}")
    unexpected = sorted(cur.models - expected_models)
    if unexpected:
        alerts.append(f"unexpected model version: {', '.join(unexpected)}")
    return alerts


def model_share(records: list[dict]) -> dict[str, float]:
    counts: dict[str, int] = defaultdict(int)
    for r in records:
        if r["model"]:
            counts[r["model"]] += 1
    total = sum(counts.values()) or 1
    return {m: c / total for m, c in sorted(counts.items())}
