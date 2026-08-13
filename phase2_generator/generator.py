"""
Phase 2 — Week 3
Core Claude API caller.
Handles raw API call, JSON extraction, and Pydantic validation.
The retry logic lives in retry_loop.py — this module is stateless.
"""

from __future__ import annotations

import json
import os
import re
from typing import Optional

import anthropic
from dotenv import load_dotenv
from loguru import logger
from pydantic import ValidationError

from phase2_generator.prompt_builder import SYSTEM_PROMPT
from phase2_generator.schemas import ScenicResponse

load_dotenv()

MODEL     = "claude-3-5-sonnet-20241022"
MAX_TOKENS = 4096

_client: Optional[anthropic.Anthropic] = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY is not set. "
                "Add it to your .env file: ANTHROPIC_API_KEY=sk-ant-..."
            )
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


def _extract_json(raw: str) -> str:
    """
    Robustly extract JSON from Claude's response.

    Handles:
      1. Clean JSON:          {"scenic_code": "..."}
      2. Fenced JSON:         ```json\n{"scenic_code": "..."}\n```
      3. JSON buried in text: some prose... {"scenic_code": "..."} ...more prose
    """
    text = raw.strip()

    # Case 1: strip markdown fences
    if text.startswith("```"):
        # Remove opening fence and optional language tag
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        # Remove closing fence
        text = re.sub(r"\n?```$", "", text)
        text = text.strip()

    # Case 2: already clean JSON
    if text.startswith("{"):
        return text

    # Case 3: extract first {...} block from mixed response
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)

    return text   # return as-is; json.loads will raise a clear error


def call_claude(user_message: str) -> ScenicResponse:
    """
    Make a single call to Claude 3.5 Sonnet.

    Args:
        user_message: The fully assembled mega-prompt (from prompt_builder.py).

    Returns:
        Validated ScenicResponse.

    Raises:
        ValueError: If the response cannot be parsed or fails Pydantic validation.
        anthropic.APIError: On network/API failures (handled by retry_loop.py).
    """
    client = _get_client()

    logger.debug(f"→ Claude ({MODEL}) | prompt length: {len(user_message):,} chars")

    message = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    # Log token usage for cost tracking
    usage = message.usage
    logger.debug(
        f"← Claude response | "
        f"input_tokens={usage.input_tokens} "
        f"output_tokens={usage.output_tokens} "
        f"stop_reason={message.stop_reason}"
    )

    raw_text = message.content[0].text

    if message.stop_reason == "max_tokens":
        logger.warning(
            "Claude hit max_tokens limit — output may be truncated. "
            "Consider increasing MAX_TOKENS or simplifying the prompt."
        )

    json_str = _extract_json(raw_text)

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Claude response is not valid JSON.\n"
            f"Error: {e}\n"
            f"Raw response (first 500 chars):\n{raw_text[:500]}"
        ) from e

    if not isinstance(data, dict):
        raise ValueError(
            f"Claude returned JSON but it is not an object. Got: {type(data).__name__}"
        )

    if "scenic_code" not in data:
        # Claude sometimes uses a different key — try to recover
        keys = list(data.keys())
        if len(keys) == 1:
            logger.warning(
                f"Claude returned key '{keys[0]}' instead of 'scenic_code' — remapping"
            )
            data = {"scenic_code": data[keys[0]]}
        else:
            raise ValueError(
                f"Claude JSON is missing 'scenic_code' key. Keys found: {keys}"
            )

    try:
        response = ScenicResponse(**data)
    except ValidationError as e:
        raise ValueError(f"Scenic code failed validation:\n{e}") from e

    logger.debug(f"scenic_code length: {len(response.scenic_code)} chars")
    return response
