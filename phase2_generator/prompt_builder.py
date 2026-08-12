"""
Phase 2 — Week 3
Constructs the mega-prompt sent to Claude 3.5 Sonnet.
Combines: system instructions + RAG context block + few-shot examples + user prompt.
"""

from __future__ import annotations

SYSTEM_PROMPT = """\
You are an expert autonomous driving scenario engineer specializing in the Scenic DSL.
Your task is to generate syntactically correct, physically plausible, and legally compliant
Scenic scenarios for use in CARLA simulation.

STRICT RULES:
1. Output ONLY valid Scenic 2.x DSL code — no explanations, no markdown fences.
2. Every scenario MUST respect the traffic laws provided in the context block.
3. All numeric values MUST be physically plausible:
   - Vehicle speed: 0–55 m/s (0–200 km/h)
   - Following distance: > 2 m
   - Time-to-collision (TTC): > 0 s
4. Never generate scenarios where an agent legally violates a red light or ignores right-of-way
   unless the scenario explicitly models an ILLEGAL behaviour by a non-ego agent.
5. Return your answer as a JSON object with a single key: "scenic_code".
"""


def build_mega_prompt(user_prompt: str, context_block: str) -> str:
    """
    Assembles the full user-turn message that gets sent to Claude.
    The system prompt is passed separately via the API system parameter.
    """
    return f"""\
=== CONTEXT BLOCK (Retrieved Traffic Laws & Examples) ===
{context_block}

=== USER REQUEST ===
{user_prompt}

Generate the Scenic 2.x scenario code. Respond with JSON only: {{"scenic_code": "<code here>"}}\
"""


def build_retry_prompt(user_prompt: str, context_block: str, error_message: str, attempt: int) -> str:
    """
    Retry variant — appends the previous error so Claude can self-correct.
    """
    return f"""\
=== CONTEXT BLOCK (Retrieved Traffic Laws & Examples) ===
{context_block}

=== USER REQUEST ===
{user_prompt}

=== PREVIOUS ATTEMPT FAILED (Attempt {attempt}) ===
Your previous Scenic code was rejected for the following reason:
{error_message}

Fix ONLY the issue described above. Do not change any other part of the scenario.
Respond with JSON only: {{"scenic_code": "<corrected code here>"}}\
"""
