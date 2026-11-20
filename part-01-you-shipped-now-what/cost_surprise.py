"""
cost_surprise.py

Two calls, same intent, very different token counts.
Shows how a prompt change that "seems harmless" creates a cost spike.

This is the cost surprise failure class: a developer rewrites a prompt to be
"more helpful" and your monthly bill doubles. No error. No alert.
You find out when the invoice arrives.

Requirements: openai>=1.0.0
Run: python cost_surprise.py
"""

import os
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# Cost reference: gpt-4o-mini as of late 2025
# Input: $0.150 per million tokens | Output: $0.600 per million tokens
INPUT_COST_PER_1M = 0.150
OUTPUT_COST_PER_1M = 0.600


def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens / 1_000_000) * INPUT_COST_PER_1M + (
        output_tokens / 1_000_000
    ) * OUTPUT_COST_PER_1M


def call_and_report(label: str, messages: list[dict]) -> None:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
    )
    usage = response.usage
    cost = estimate_cost(usage.prompt_tokens, usage.completion_tokens)
    print(f"\n--- {label} ---")
    print(f"  Input tokens:  {usage.prompt_tokens}")
    print(f"  Output tokens: {usage.completion_tokens}")
    print(f"  Total tokens:  {usage.total_tokens}")
    print(f"  Est. cost:     ${cost:.6f}")


# Version 1: terse prompt — what a thoughtful developer writes
terse_messages = [
    {"role": "user", "content": "Summarize this error in one sentence: ConnectionRefusedError on port 5432"}
]

# Version 2: padded prompt — what a developer writes when "being helpful"
# Extra context, role framing, examples, and output instructions
padded_messages = [
    {
        "role": "system",
        "content": (
            "You are a senior site reliability engineer with 10 years of experience in "
            "PostgreSQL, distributed systems, and production incident response. "
            "You communicate clearly and precisely, using technical language appropriate "
            "for a team of experienced engineers. Always structure your response with a "
            "clear diagnosis, likely root cause, and recommended immediate action."
        ),
    },
    {
        "role": "user",
        "content": (
            "I need you to analyze the following error message and provide a comprehensive "
            "technical summary. The error occurred in our production environment during "
            "peak traffic at 14:32 UTC. Please include: (1) what this error means, "
            "(2) the most likely root cause in our context, (3) the immediate steps to "
            "mitigate, and (4) a one-sentence summary suitable for our status page.\n\n"
            "Error: ConnectionRefusedError on port 5432\n\n"
            "Context: We are running PostgreSQL 15 on AWS RDS, with a pgBouncer connection "
            "pool. This is part of our order processing pipeline. The error appears in "
            "approximately 12% of requests and started 8 minutes ago."
        ),
    },
]

print("Comparing two prompts with the same intent...\n")
call_and_report("Terse prompt (thoughtful)", terse_messages)
call_and_report("Padded prompt ('more helpful')", padded_messages)

print("\n" + "=" * 50)
print("At 10,000 requests/day, that difference compounds fast.")
print("No alarm fires. The bill just comes at the end of the month.")
