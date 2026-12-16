# Part 5: Right Model, Right Task, Right Price

A small, standard-library-only version of the model selection pieces from the article: a pricing table and cost calculator, a router that picks the cheapest model in the tiers a task allows, and a substitution gate that checks a proposed model swap on your own cases before a staged rollout.

| File | Purpose |
|------|---------|
| `pricing.json` | Three model tiers with price per 1M input and output tokens and context window. **Illustrative numbers, not a provider price list.** |
| `cost.py` | `request_cost` and `monthly_cost` from the pricing table |
| `router.py` | `TASK_TIERS` (task type to allowed tiers) and `choose_model` (cheapest allowed model whose context window fits) |
| `substitute.py` | `check`: runs one task's cases on the current and candidate model, blocks a drop larger than `MAX_DROP`. `in_rollout`: stable hash bucket for 10% / 50% / 100% stages |
| `stub_model.py` | Deterministic stand-ins for the three tiers, driven by a capability table |
| `cases.jsonl` | Twelve cases across routing, classification, extraction, formatting and reasoning |
| `demo.py` | Routes a traffic mix, compares cost to all-frontier, gates four proposed swaps, shows rollout buckets |
| `test_part05.py` | pytest suite |

## Run

```
pip install -r requirements.txt
python demo.py --stub
python -m pytest -v
```

Python 3.11 or newer.

## How it connects to earlier parts

The gate is the Part 2 eval check and the Part 4 prompt gate, with the model as the thing that changes. In production, log the exact model name per request (Part 3) so a swap shows up in your traces.

## Caveats

- **Stub only.** `demo.py` needs `--stub` and has no live-model mode. To gate real models, pass `check` two functions with the signature `(user_input) -> str`.
- **Prices are placeholders.** Replace `pricing.json` with current numbers from your provider's pricing page, and date them, before you trust any cost output. The model names are generic on purpose.
- **The stub capability table is an assumption.** It is written so the gate has something to catch (small models fail reasoning and extraction). Real models will not fail that cleanly. Measure them on your own cases.
- The demo shows a gap worth noticing: the router allows extraction on tier 2 or 3 and picks tier 3 on price, and the gate then blocks that swap. The router proposes; the gate decides.
- Twelve keyword-scored cases show the mechanism and are far too few to approve a real swap. With 2 or 3 cases per task, one miss moves the pass rate by 33 to 50 points.
- Shadow mode, per-stage quality monitoring and the latency criteria (time to first token, total latency) from the article are not implemented here.
- The traffic mix in `demo.py` is invented for illustration.