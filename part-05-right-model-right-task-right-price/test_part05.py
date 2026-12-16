import pytest

import cost
import router
import substitute
from stub_model import make_stub


@pytest.fixture(scope="module")
def models():
    return cost.load_models()


@pytest.fixture(scope="module")
def cases():
    return substitute.load_cases()


def by_name(models, name):
    return next(m for m in models if m.name == name)


def test_request_cost_uses_per_million_prices(models):
    m = by_name(models, "frontier-large")
    assert cost.request_cost(m, 1_000_000, 0) == pytest.approx(m.input_per_m)
    assert cost.request_cost(m, 0, 1_000_000) == pytest.approx(m.output_per_m)


def test_monthly_cost_scales_with_requests(models):
    m = by_name(models, "mid-small")
    assert cost.monthly_cost(m, 10, 500, 100) == pytest.approx(10 * cost.request_cost(m, 500, 100))


def test_router_picks_cheapest_allowed_model(models):
    assert router.choose_model("classification", models, 300, 10).name == "small-fast"
    assert router.choose_model("reasoning", models, 3000, 600).name == "frontier-large"


def test_router_respects_context_window(models):
    # small-fast has an 8,000 token window, so a long extraction must go to mid-small
    assert router.choose_model("extraction", models, 20_000, 100).name == "mid-small"


def test_router_raises_when_nothing_fits(models):
    with pytest.raises(router.NoModelFits):
        router.choose_model("routing", models, 50_000, 10)


def test_router_rejects_unknown_task(models):
    with pytest.raises(KeyError):
        router.choose_model("poetry", models, 10, 10)


def test_every_case_task_has_a_route(cases):
    assert {c["task"] for c in cases} <= set(router.TASK_TIERS)


def test_gate_passes_simple_task_on_small_model(cases):
    r = substitute.check("classification", make_stub("frontier-large"), make_stub("small-fast"), cases)
    assert r.passed and r.candidate == r.current == 1.0


def test_gate_blocks_reasoning_on_mid_model(cases):
    r = substitute.check("reasoning", make_stub("frontier-large"), make_stub("mid-small"), cases)
    assert not r.passed and r.candidate == 0.0


def test_gate_allows_a_drop_within_max_drop(cases):
    task_cases = [c for c in cases if c["task"] == "routing"]
    good = make_stub("frontier-large")
    first_miss = task_cases[0]["input"]
    flaky = lambda text: "I am not sure." if text == first_miss else good(text)  # 1 of 3 wrong
    assert not substitute.check("routing", good, flaky, cases).passed
    assert substitute.check("routing", good, flaky, cases, max_drop=0.5).passed


def test_gate_refuses_to_pass_with_no_cases():
    with pytest.raises(ValueError):
        substitute.check("routing", lambda t: "", lambda t: "", [])


def test_rollout_bucket_is_stable_and_monotonic():
    assert substitute.in_rollout("req-1", 0.5) == substitute.in_rollout("req-1", 0.5)
    ids = [f"r{i}" for i in range(2000)]
    at_10 = {i for i in ids if substitute.in_rollout(i, 0.10)}
    at_50 = {i for i in ids if substitute.in_rollout(i, 0.50)}
    assert at_10 <= at_50
    assert all(substitute.in_rollout(i, 1.0) for i in ids)
    assert 0.05 < len(at_10) / len(ids) < 0.15