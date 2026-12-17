"""
demo.py
Shows the model-selection decision as three small, checkable steps:
  1. route each task type to the cheapest model in its allowed tiers
  2. compare monthly cost against sending everything to the frontier model
  3. gate each proposed swap with the same cases, then show staged rollout

Run:
    python demo.py --stub
"""
import argparse
import sys

import cost
import router
import substitute
from stub_model import make_stub

# Illustrative traffic: task -> (share of requests, input tokens, output tokens)
TRAFFIC = {
    "routing": (0.30, 200, 10),
    "classification": (0.20, 300, 10),
    "extraction": (0.15, 500, 100),
    "reasoning": (0.25, 3000, 600),
    "formatting": (0.10, 400, 150),
}
REQUESTS_PER_MONTH = 1_000_000


def show_routing_and_cost(models):
    frontier = next(m for m in models if m.tier == 1)
    all_frontier = routed = 0.0
    print("1. Routing and monthly cost (pricing.json is illustrative)")
    print(f"   {'task':<15}{'model':<16}{'$/month routed':>16}{'$/month frontier':>18}")
    for task, (share, tin, tout) in TRAFFIC.items():
        n = int(REQUESTS_PER_MONTH * share)
        model = router.choose_model(task, models, tin, tout)
        r, f = cost.monthly_cost(model, n, tin, tout), cost.monthly_cost(frontier, n, tin, tout)
        routed, all_frontier = routed + r, all_frontier + f
        print(f"   {task:<15}{model.name:<16}{r:>16,.2f}{f:>18,.2f}")
    print(f"   {'TOTAL':<31}{routed:>16,.2f}{all_frontier:>18,.2f}")
    print(f"   routed spend is {routed / all_frontier:.1%} of all-frontier spend\n")


def show_gate(cases):
    frontier = make_stub("frontier-large")
    print("2. Substitution gate (stub models, max drop {:.0%})".format(substitute.MAX_DROP))
    proposals = [("classification", "small-fast"), ("formatting", "small-fast"),
                 ("reasoning", "mid-small"), ("extraction", "small-fast")]
    for task, candidate in proposals:
        r = substitute.check(task, frontier, make_stub(candidate), cases)
        verdict = "PASS " if r.passed else "BLOCK"
        print(f"   {verdict} {task:<15} frontier-large -> {candidate:<10} "
              f"{r.current:.0%} -> {r.candidate:.0%} on {r.cases} cases")
    print()


def show_rollout():
    ids = [f"req-{i}" for i in range(10_000)]
    print("3. Staged rollout (stable hash bucket over 10,000 request IDs)")
    for stage in substitute.ROLLOUT_STAGES:
        n = sum(substitute.in_rollout(i, stage) for i in ids)
        print(f"   target {stage:>4.0%}: {n:>5} requests on the candidate ({n / len(ids):.1%})")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stub", action="store_true", help="required: this part has no live-model mode")
    if not parser.parse_args().stub:
        print("This demo only runs with --stub.", file=sys.stderr)
        return 2
    models, cases = cost.load_models(), substitute.load_cases()
    show_routing_and_cost(models)
    show_gate(cases)
    show_rollout()
    return 0


if __name__ == "__main__":
    sys.exit(main())