"""
Phase 2 — Week 3-4
Core generate_scenario() function.
Sends the mega-prompt to Claude 3.5 Sonnet and parses the response.
The retry loop lives in retry_loop.py and calls this module.
"""

from __future__ import annotations

import json
import os

import anthropic
from dotenv import load_dotenv
from loguru import logger
from pydantic import ValidationError

from phase2_generator.prompt_builder import SYSTEM_PROMPT, build_mega_prompt
from phase2_generator.schemas import ScenicResponse

load_dotenv()

_client: anthropic.Anthropic | None = None

MAX_TOKENS = 4096
MODEL = "claude-3-5-sonnet-20241022"


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    return _client


def call_claude(user_message: str) -> ScenicResponse:
    """
    Single API call to Claude. Returns a validated ScenicResponse.
    Raises ValueError if the response cannot be parsed or validated.
    """
    client = _get_client()

    logger.debug(f"Calling Claude ({MODEL}) — message length: {len(user_message)} chars")

    message = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    raw_text = message.content[0].text.strip()
    logger.debug(f"Raw Claude response: {raw_text[:200]}")

    # Strip markdown code fences if Claude adds them despite instructions
    if raw_text.startswith("```"):
        raw_text = raw_text.split("```")[1]
        if raw_text.startswith("json"):
            raw_text = raw_text[4:]
        raw_text = raw_text.strip()

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Claude did not return valid JSON: {e}\nRaw: {raw_text}") from e

    try:
        response = ScenicResponse(**data)
    except ValidationError as e:
        raise ValueError(f"Pydantic validation failed: {e}") from e

    return response


def generate_raw(user_prompt: str, context_block: str) -> ScenicResponse:
    """Single-shot generation — no retry. Used internally by retry_loop.py."""
    message = build_mega_prompt(user_prompt, context_block)
    return call_claude(message)
