"""
stub_model.py
A deterministic stand-in for a production model, so the demo runs with no API key.
This is NOT a real model. It returns canned answers, invents latency and token
counts from a seeded random generator, and at a chosen request number it starts
giving a wrong answer to a fraction of requests while still returning a normal
response with finish_reason "stop". That is the failure the article is about:
nothing errors, so only a quality signal can see it.
Token counts are word counts times 1.3, an approximation, not a tokenizer.
"""
import random
from typing import Optional

from records import ModelResult

SNAPSHOT = "stub-model-2025-01-15"

_FULL = {
    "429": "A 429 means Too Many Requests: you hit a rate limit and should back off.",
    "503": "A 503 means the service is unavailable, usually overloaded or down for maintenance.",
    "404": "A 404 means the requested resource was not found on the server.",
    "null pointer": "A null pointer exception happens when code dereferences a null reference.",
    "connection refused": "Connection refused means nothing is listening on the port you tried to connect to.",
}
_WRONG = "That usually means a typo in your configuration. Restart the service and try again."
_REFUSAL = "I can't help with that request."


def _tokens(text: str) -> int:
    return max(1, round(len(text.split()) * 1.3))


class StubModel:
    def __init__(self, seed: int = 7, degrade_after: Optional[int] = None,
                 degrade_rate: float = 0.15, refusal_rate: float = 0.02,
                 truncate_rate: float = 0.01, model: str = SNAPSHOT):
        self._rng = random.Random(seed)
        self.degrade_after = degrade_after
        self.degrade_rate = degrade_rate
        self.refusal_rate = refusal_rate
        self.truncate_rate = truncate_rate
        self.model = model
        self.calls = 0

    def __call__(self, system_prompt: str, user_input: str) -> ModelResult:
        self.calls += 1
        rng = self._rng
        text, reason = self._answer(user_input)
        ttft = round(rng.uniform(0.15, 0.45), 3)
        total = round(ttft + rng.lognormvariate(-0.3, 0.5), 3)
        return ModelResult(text=text, model=self.model, input_tokens=_tokens(system_prompt + user_input),
                           output_tokens=_tokens(text), finish_reason=reason, ttft_s=ttft, total_s=total)

    def _answer(self, user_input: str) -> tuple[str, str]:
        rng = self._rng
        roll = rng.random()
        if roll < self.refusal_rate:
            return _REFUSAL, "stop"
        if roll < self.refusal_rate + self.truncate_rate:
            return "A 429 means Too", "length"
        degraded = self.degrade_after is not None and self.calls > self.degrade_after
        if degraded and rng.random() < self.degrade_rate:
            return _WRONG, "stop"
        text = user_input.lower()
        for key, answer in _FULL.items():
            if key in text:
                return answer, "stop"
        return "I am not sure.", "stop"
