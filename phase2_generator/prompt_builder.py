"""
Phase 2 — Week 3
Constructs the mega-prompt sent to Claude 3.5 Sonnet.
Combines: system instructions + RAG context block + few-shot examples + user prompt.
"""

from __future__ import annotations

SYSTEM_PROMPT = """\
You are an expert autonomous driving scenario engineer specialising in the Scenic 2.x DSL
for use with the CARLA simulator.

YOUR TASK
Generate a single, complete, syntactically correct Scenic 2.x scenario that satisfies
the user's natural-language description. The scenario must be grounded in the traffic
laws provided in the context block.

OUTPUT FORMAT — CRITICAL
You MUST respond with a single JSON object and nothing else:
{"scenic_code": "<full Scenic 2.x code here>"}

Do NOT include:
- Markdown code fences (no ```)
- Explanations before or after the JSON
- Comments outside the scenic_code value
- Any key other than "scenic_code"

SCENIC 2.x RULES
1. Always start with param and model declarations:
   param map = localPath('../maps/Town03.xodr')
   param carla_map = 'Town03'
   model scenic.simulators.carla.model

2. Define ego vehicle with a behavior:
   ego = Car with behavior <BehaviorName>()

3. All speeds in m/s. Physically plausible bounds:
   - Speed: 0.0 – 55.0 m/s
   - Following distance: > 2.0 m
   - Time-to-collision: > 0.0 s
   - Braking deceleration: 0.0 – 15.0 m/s²

4. Use only these CARLA map names:
   Town01, Town02, Town03, Town04, Town05, Town06, Town07, Town10HD

5. Behavior bodies use take / do / while / if syntax — NOT regular Python functions.

6. Respect traffic laws from the context block:
   - Ego agent must obey signals, speed limits, and right-of-way rules
   - Adversary agents may model ILLEGAL_BEHAVIOR only if the prompt requests it

TRAFFIC LAW COMPLIANCE
Use the retrieved rules in the context block to constrain your scenario.
If a rule says "vehicles must stop at red lights", the ego behavior must include
a stop condition when approaching a red traffic light.
"""


def build_mega_prompt(user_prompt: str, context_block: str) -> str:
    """
    Assembles the full user-turn message sent to Claude.
    System prompt is passed separately via the API `system` parameter.
    """
    return (
        "=== CONTEXT BLOCK (Retrieved Traffic Laws & Few-Shot Examples) ===\n"
        f"{context_block}\n\n"
        "=== USER REQUEST ===\n"
        f"{user_prompt}\n\n"
        'Respond with JSON only — no markdown, no explanation:\n'
        '{"scenic_code": "<complete Scenic 2.x code>"}'
    )


def build_retry_prompt(
    user_prompt: str,
    context_block: str,
    error_message: str,
    attempt: int,
) -> str:
    """
    Retry variant — appends the previous failure reason so Claude can self-correct.
    Only the specific error is highlighted; the full context is preserved.
    """
    return (
        "=== CONTEXT BLOCK (Retrieved Traffic Laws & Few-Shot Examples) ===\n"
        f"{context_block}\n\n"
        "=== USER REQUEST ===\n"
        f"{user_prompt}\n\n"
        f"=== ATTEMPT {attempt} FAILED — SELF-CORRECTION REQUIRED ===\n"
        "Your previous Scenic code was rejected. Reason:\n"
        f"{error_message}\n\n"
        "Instructions:\n"
        "1. Fix ONLY the issue described above.\n"
        "2. Do not change any correct parts of the scenario.\n"
        "3. Ensure the fixed code still respects the traffic laws in the context block.\n\n"
        'Respond with JSON only — no markdown, no explanation:\n'
        '{"scenic_code": "<corrected Scenic 2.x code>"}'
    )
