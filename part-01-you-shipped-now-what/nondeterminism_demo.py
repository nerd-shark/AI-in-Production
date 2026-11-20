"""
nondeterminism_demo.py

Sends the same prompt five times and prints each response.
The point: same input, different output each run.
No error raised. No alert fired. Just drift.

This is the first assumption that breaks when you run AI in production:
same input does NOT guarantee same output.

Requirements: openai>=1.0.0
Run: python nondeterminism_demo.py
"""

import os
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

PROMPT = "In one sentence, what is the most important thing to know about deploying AI to production?"

print(f"Sending the same prompt {5} times...\n")
print(f"Prompt: {PROMPT!r}\n")
print("-" * 60)

for i in range(1, 6):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": PROMPT}],
        temperature=1.0,  # Default temperature — not zero, because production LLMs don't run at zero
    )
    answer = response.choices[0].message.content.strip()
    print(f"Run {i}: {answer}")

print("-" * 60)
print("\nSame prompt. Different answers. No exceptions thrown.")
print("This is what your on-call engineer is looking at at 2 AM.")
