"""
Phase 2 — Week 3
Core API caller using OpenAI GPT-4o.
GPT-4o is used because Anthropic Claude is geo-restricted in Nigeria.
The interface is identical — swap MODEL and client if Claude becomes available.
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import json
import os
import re
from typing import Optional

from dotenv import load_dotenv
from loguru import logger
from openai import OpenAI
from pydantic import ValidationError

from phase2_generator.prompt_builder import SYSTEM_PROMPT
from phase2_generator.schemas import ScenicResponse

load_dotenv()

MODEL      = "gpt-4o"
MAX_TOKENS = 4096

_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. "
                "Add it to your .env file: OPENAI_API_KEY=sk-..."
            )
        _client = OpenAI(api_key=api_key)
    return _client


def _extract_json(raw: str) -> str:
    """
    Robustly extract JSON from the model response.
    Handles clean JSON, markdown-fenced JSON, and JSON buried in prose.
    """
    text = raw.strip()

    # Strip markdown fences
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
        text = text.strip()

    # Already clean JSON
    if text.startswith("{"):
        return text

    # Extract first {...} block from mixed response
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)

    return text


def call_llm(user_message: str) -> ScenicResponse:
    """
    Single call to GPT-4o. Returns a validated ScenicResponse.

    Args:
        user_message: Fully assembled mega-prompt from prompt_builder.py.

    Returns:
        Validated ScenicResponse containing scenic_code.

    Raises:
        ValueError: If response cannot be parsed or fails Pydantic validation.
    """
    client = _get_client()

    logger.debug(f"→ GPT-4o | prompt length: {len(user_message):,} chars")

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        response_format={"type": "json_object"},  # forces valid JSON output
        temperature=0.2,   # low temperature = consistent, deterministic code
    )

    raw_text = response.choices[0].message.content or ""
    finish_reason = response.choices[0].finish_reason

    logger.debug(
        f"← GPT-4o response | "
        f"input_tokens={response.usage.prompt_tokens} "
        f"output_tokens={response.usage.completion_tokens} "
        f"finish={finish_reason}"
    )

    if finish_reason == "length":
        logger.warning(
            "GPT-4o hit max_tokens — output may be truncated. "
            "Consider increasing MAX_TOKENS or simplifying the prompt."
        )

    json_str = _extract_json(raw_text)

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Model response is not valid JSON.\n"
            f"Error: {e}\n"
            f"Raw response:\n{raw_text[:500]}"
        ) from e

    if not isinstance(data, dict):
        raise ValueError(
            f"Model returned JSON but it is not an object. Got: {type(data).__name__}"
        )

    # Recover if model used a different key name
    if "scenic_code" not in data:
        keys = list(data.keys())
        if len(keys) == 1:
            logger.warning(f"Model used key '{keys[0]}' instead of 'scenic_code' — remapping")
            data = {"scenic_code": data[keys[0]]}
        else:
            raise ValueError(
                f"Response JSON missing 'scenic_code' key. Keys found: {keys}"
            )

    try:
        result = ScenicResponse(**data)
    except ValidationError as e:
        raise ValueError(f"Scenic code failed validation:\n{e}") from e

    logger.debug(f"scenic_code length: {len(result.scenic_code)} chars")
    return result


# Keep call_claude as an alias so retry_loop.py needs no changes
call_claude = call_llm


if __name__ == "__main__":
    import sys
    load_dotenv()

    from phase2_generator.prompt_builder import build_mega_prompt

    prompt = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "Ego vehicle approaches a red traffic light at an urban intersection and stops correctly"
    )

    context_block = (
        "=== RELEVANT TRAFFIC LAWS ===\n"
        "[MUTCD-4D.01] Vehicles must stop at red traffic signals at intersections.\n"
        "[VIENNA-ART23] Driver must obey all traffic signals and road markings.\n"
    )

    print(f"Prompt: {prompt}")
    print(f"Model : {MODEL}")
    print("-" * 55)

    message = build_mega_prompt(prompt, context_block)
    result  = call_llm(message)

    print("SUCCESS")
    print()
    print("=== GENERATED SCENIC CODE ===")
    print(result.scenic_code)
