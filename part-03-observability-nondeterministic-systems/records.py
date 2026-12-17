"""
records.py
The two data shapes the rest of Part 3 passes around: what a model call
returns (ModelResult) and what we write to the log for it (LogRecord).

LogRecord deliberately has no prompt text and no response text. It carries
the template ID and version, and a short hash of the input so you can
correlate repeats without storing user data.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ModelResult:
    text: str
    model: str            # exact snapshot, e.g. "gpt-4o-mini-2024-07-18", not "gpt-4o-mini"
    input_tokens: int
    output_tokens: int
    finish_reason: str    # stop | length | content_filter | tool_calls
    ttft_s: float         # time to first token
    total_s: float        # total completion time


@dataclass(frozen=True)
class LogRecord:
    kind: str             # always "request"; spans use kind "span"
    trace_id: str
    request_no: int
    feature: str
    session_id: str
    template_id: str
    template_version: str
    experiment: Optional[str]
    input_sha: str
    model: Optional[str]
    input_tokens: int
    output_tokens: int
    ttft_s: float
    total_s: float
    finish_reason: Optional[str]
    refused: bool
    malformed: bool
    error: Optional[str]
