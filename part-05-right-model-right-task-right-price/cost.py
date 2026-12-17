"""
cost.py
Cost per request and per month from a pricing table. Prices live in pricing.json
so changing a price is a data edit, not a code change.
"""
import json
from dataclasses import dataclass
from pathlib import Path

PRICING_PATH = Path(__file__).parent / "pricing.json"


@dataclass(frozen=True)
class Model:
    name: str
    tier: int  # 1 = frontier, 2 = mid, 3 = small and fast
    input_per_m: float  # dollars per 1M input tokens
    output_per_m: float  # dollars per 1M output tokens
    context_window: int


def load_models(path: Path = PRICING_PATH) -> list[Model]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Model(**m) for m in data["models"]]


def request_cost(model: Model, input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * model.input_per_m + output_tokens * model.output_per_m) / 1_000_000


def monthly_cost(model: Model, requests: int, input_tokens: int, output_tokens: int) -> float:
    return requests * request_cost(model, input_tokens, output_tokens)