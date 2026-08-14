"""
Phase 2 — Week 4
Retry loop with automatic self-correction.

On each failure the error message is appended to the prompt so the
model can fix the specific issue on the next attempt.
Max 3 attempts before raising GenerationFailed.

Token cost per scenario (approximate GPT-4o rates):
  Attempt 1: ~3000 input + ~400 output tokens  (~$0.02)
  Attempt 2: ~3400 input + ~400 output tokens  (error appended)
  Attempt 3: ~3800 input + ~400 output tokens
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import time
from dataclasses import dataclass, field
from typing import List

from dotenv import load_dotenv
from loguru import logger
from openai import RateLimitError, APIStatusError

from phase2_generator.generator import call_llm
from phase2_generator.prompt_builder import build_mega_prompt, build_retry_prompt
from phase2_generator.schemas import ScenicResponse

load_dotenv()

MAX_RETRIES   = 3
RETRY_DELAY_S = 1.5   # seconds between retries


class GenerationFailed(Exception):
    """Raised when all retry attempts are exhausted."""
    pass


@dataclass
class GenerationResult:
    scenic_code:         str
    attempts:            int
    errors:              List[str] = field(default_factory=list)
    success:             bool = True
    total_input_tokens:  int = 0
    total_output_tokens: int = 0


def generate_scenario(
    user_prompt:   str,
    context_block: str,
    max_retries:   int = MAX_RETRIES,
) -> GenerationResult:
    """
    Generate a Scenic scenario with automatic self-correction retry.

    Flow:
      Attempt 1 : build_mega_prompt  → call_llm → validate
      Attempt N : build_retry_prompt → call_llm → validate
                  (previous error appended so model can self-correct)

    Args:
        user_prompt:   Natural-language scenario description.
        context_block: RAG context from Phase 1 (laws + few-shot examples).
        max_retries:   Maximum generation attempts (default 3).

    Returns:
        GenerationResult on success.

    Raises:
        GenerationFailed: After max_retries consecutive failures.
    """
    errors: List[str] = []
    current_message = build_mega_prompt(user_prompt, context_block)

    for attempt in range(1, max_retries + 1):
        logger.info(f"Generation attempt {attempt}/{max_retries}")

        try:
            response: ScenicResponse = call_llm(current_message)
            logger.success(f"✓ Scenario generated on attempt {attempt}")
            return GenerationResult(
                scenic_code=response.scenic_code,
                attempts=attempt,
                errors=errors,
                success=True,
            )

        except RateLimitError:
            wait = 10 * attempt
            logger.warning(f"Rate limit hit — waiting {wait}s before retry")
            time.sleep(wait)
            errors.append(f"RateLimitError on attempt {attempt}")

        except APIStatusError as e:
            error_msg = f"API error {e.status_code}: {e.message}"
            errors.append(error_msg)
            logger.error(error_msg)
            # Non-retryable errors
            if e.status_code in (400, 401, 403):
                raise GenerationFailed(
                    f"Non-retryable API error: {error_msg}"
                ) from e

        except ValueError as e:
            error_msg = str(e)
            errors.append(error_msg)
            logger.warning(f"Attempt {attempt} validation failed: {error_msg[:120]}")

        except Exception as e:
            error_msg = f"{type(e).__name__}: {e}"
            errors.append(error_msg)
            logger.error(f"Attempt {attempt} unexpected error: {error_msg}")

        # Build self-correcting prompt for next attempt
        if attempt < max_retries:
            time.sleep(RETRY_DELAY_S)
            current_message = build_retry_prompt(
                user_prompt=user_prompt,
                context_block=context_block,
                error_message=errors[-1],
                attempt=attempt,
            )

    raise GenerationFailed(
        f"All {max_retries} generation attempts failed.\n"
        + "\n".join(f"  [{i+1}] {e}" for i, e in enumerate(errors))
    )


if __name__ == "__main__":
    import sys
    load_dotenv()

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

    print(f"Prompt : {prompt}")
    print("-" * 55)

    try:
        result = generate_scenario(prompt, context_block)
        print(f"Success  : {result.success}")
        print(f"Attempts : {result.attempts}")
        print()
        print("=== GENERATED SCENIC CODE ===")
        print(result.scenic_code)
    except GenerationFailed as e:
        print(f"FAILED: {e}")
        sys.exit(1)
