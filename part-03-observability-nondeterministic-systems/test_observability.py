import json

import pytest

import demo
import observability as obs
from records import ModelResult
from stub_model import SNAPSHOT, StubModel


def _call(model, sink, text="What does a 429 HTTP error mean?", **kw):
    return obs.instrumented_call(model, sink, system_prompt="sys", user_input=text, feature="f",
                                 session_id="s1", template_id="t", template_version="v1", request_no=1, **kw)


def _fixed(text, finish="stop", model=SNAPSHOT):
    return lambda sp, ui: ModelResult(text, model, 10, 20, finish, 0.2, 1.0)


def test_log_record_has_required_fields_and_no_prompt_text():
    sink = obs.ListSink()
    user_input = "my ssn is 123-45-6789, what does 429 mean"
    _call(_fixed("ok"), sink, text=user_input)
    line = json.dumps(sink.records[0])
    assert "123-45-6789" not in line
    rec = sink.records[0]
    assert rec["model"] == SNAPSHOT and rec["finish_reason"] == "stop"
    assert rec["template_id"] == "t" and rec["template_version"] == "v1"
    assert rec["input_tokens"] == 10 and rec["output_tokens"] == 20 and rec["ttft_s"] == 0.2


def test_error_is_logged_then_raised():
    sink = obs.ListSink()

    def boom(sp, ui):
        raise TimeoutError("upstream")

    with pytest.raises(TimeoutError):
        _call(boom, sink)
    assert sink.records[0]["error"] == "TimeoutError: upstream"


def test_refusal_and_malformed_detection():
    sink = obs.ListSink()
    _, rec = _call(_fixed("I can't help with that request."), sink)
    assert rec.refused
    _, rec = _call(_fixed("not json"), sink, expect_json=True)
    assert rec.malformed
    _, rec = _call(_fixed('{"a": 1}'), sink, expect_json=True)
    assert not rec.malformed


def test_span_records_status_and_attrs():
    sink = obs.ListSink()
    tracer = obs.Tracer(sink)
    with tracer.span("t1", "retrieve") as attrs:
        attrs["doc_ids"] = ["a"]
    with pytest.raises(ValueError):
        with tracer.span("t1", "parse"):
            raise ValueError("x")
    assert sink.records[0]["attrs"] == {"doc_ids": ["a"]} and sink.records[0]["status"] == "ok"
    assert sink.records[1]["status"] == "error"


def test_sampler_always_scores_triggered_requests():
    sampler = obs.Sampler(base_rate=0.0, floor_rate=0.0)
    sink = obs.ListSink()
    _, truncated = _call(_fixed("cut", finish="length"), sink)
    _, refused = _call(_fixed("I cannot help with that"), sink)
    _, normal = _call(_fixed("fine"), sink)
    assert sampler.decide(truncated) == "triggered"
    assert sampler.decide(refused) == "triggered"
    assert sampler.decide(normal) is None


def test_sampler_random_rate_is_close_to_base_rate():
    sampler = obs.Sampler(base_rate=0.05, floor_rate=0.0, seed=3)
    _, rec = _call(_fixed("fine"), obs.ListSink())
    hits = sum(1 for _ in range(4000) if sampler.decide(rec) == "random")
    assert 140 < hits < 260


def test_sampler_floor_keeps_each_feature_covered():
    sampler = obs.Sampler(base_rate=0.0, floor_rate=0.05)
    sink = obs.ListSink()
    _, quiet = obs.instrumented_call(_fixed("fine"), sink, system_prompt="s", user_input="u", feature="rare",
                                     session_id="s", template_id="t", template_version="v1", request_no=1)
    reasons = [sampler.decide(quiet) for _ in range(100)]
    assert reasons.count("stratified") >= 5


def _stats(**over):
    base = dict(requests=100, error_rate=0.0, p95_total_s=2.0, tokens_per_request=100.0, refusal_rate=0.01,
                models=frozenset({SNAPSHOT}), scored=40, quality=0.95)
    base.update(over)
    return obs.WindowStats(**base)


def test_alerts_quiet_when_nothing_changed():
    assert obs.check_alerts(_stats(), _stats(), {SNAPSHOT}) == []


def test_quality_alert_needs_ten_percent_drop_and_enough_samples():
    assert obs.check_alerts(_stats(), _stats(quality=0.88), {SNAPSHOT}) == []
    assert any("quality" in a for a in obs.check_alerts(_stats(), _stats(quality=0.80), {SNAPSHOT}))
    assert obs.check_alerts(_stats(), _stats(quality=0.50, scored=5), {SNAPSHOT}) == []


def test_token_refusal_and_version_alerts():
    assert any("tokens" in a for a in obs.check_alerts(_stats(), _stats(tokens_per_request=350), {SNAPSHOT}))
    assert any("refusal" in a for a in obs.check_alerts(_stats(), _stats(refusal_rate=0.12), {SNAPSHOT}))
    assert any("model version" in a for a in
               obs.check_alerts(_stats(), _stats(models=frozenset({"other-2025"})), {SNAPSHOT}))


def test_triggered_samples_do_not_move_quality():
    stats = obs.build_stats([], [("random", 1.0), ("triggered", 0.0), ("stratified", 1.0)])
    assert stats.quality == 1.0 and stats.scored == 2


def test_stub_degrades_without_errors_and_demo_catches_it():
    sink = obs.ListSink()
    scored = demo.run_traffic(sink)
    requests = [r for r in sink.records if r["kind"] == "request"]
    assert all(r["error"] is None for r in requests)
    base = obs.build_stats([r for r in requests if r["request_no"] <= 200],
                           [(why, s) for n, why, s in scored if n <= 200])
    last = obs.build_stats([r for r in requests if r["request_no"] > 1000],
                           [(why, s) for n, why, s in scored if n > 1000])
    assert obs.check_alerts(base, base, {SNAPSHOT}) == []
    assert any("quality" in a for a in obs.check_alerts(base, last, {SNAPSHOT}))


def test_stub_is_deterministic():
    a, b = StubModel(seed=1), StubModel(seed=1)
    assert [a("s", "429?") for _ in range(20)] == [b("s", "429?") for _ in range(20)]
