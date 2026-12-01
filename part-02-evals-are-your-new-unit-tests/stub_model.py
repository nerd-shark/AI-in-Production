"""
stub_model.py
A deterministic stand-in for the model, so the eval harness runs with no API key.

This is NOT a real model. It returns canned answers keyed on the input, and it
degrades on purpose when the system prompt asks for extreme brevity, so the
regression check has something real to catch. Use it to test the harness,
not to learn anything about an LLM.
"""
import re

_FULL = {
    "429": "A 429 means Too Many Requests: you hit a rate limit and should back off.",
    "503": "A 503 means the service is unavailable, usually overloaded or down for maintenance.",
    "404": "A 404 means the requested resource was not found on the server.",
    "null pointer": "A null pointer exception happens when code dereferences a null reference.",
    "connection refused": "Connection refused means nothing is listening on the port you tried to connect to.",
}

_TERSE = {
    "429": "Too many requests.",
    "503": "Server error.",
    "404": "Missing page.",
    "null pointer": "A bad reference.",
    "connection refused": "Can't reach it.",
}

TERSE_MARKER = "as few words as possible"


def stub_call_model(system_prompt: str, user_input: str) -> str:
    table = _TERSE if TERSE_MARKER in system_prompt.lower() else _FULL
    text = user_input.lower()
    for key, answer in table.items():
        if key in text:
            return answer
    return "I am not sure."


def stub_judge(prompt: str) -> str:
    """Deterministic judge: 5 if the response contains the expected keyword, else 2."""
    expected = re.search(r"EXPECTED: (.*)", prompt).group(1).strip().lower()
    response = re.search(r"RESPONSE: (.*)", prompt).group(1).lower()
    return "5" if expected in response else "2"
