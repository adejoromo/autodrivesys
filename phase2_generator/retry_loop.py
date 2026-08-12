"""
Phase 2 — Week 4
Retry loop: wraps generate_raw() with automatic error-correction.
On failure, appends the error message to the prompt and retries up to MAX_RETRIES times.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from loguru import logger

from phase2_generator.generator import call_claude
from phase2_generator.prompt_builder import build_mega_prompt, build_retry_prompt
from phase2_generator.schemas import ScenicResponse

MAX_RETRIES = 3


class GenerationFailed(Exception):
    """Raised when all retry attempts are exhausted."""
    pass


@dataclass
class GenerationResult:
    scenic_code: str
    attempts: int
    errors: List[str] = field(default_factory=list)
    success: bool = True


def generate_scenario(user_prompt: str, context_block: str) -> GenerationResult:
    """
    Main entry point for Phase 2.
    Attempts to generate valid Scenic code, retrying on any error up to MAX_RETRIES.

    Args:
        user_prompt:    Natural language scenario description from the user.
        context_block:  RAG-retrieved traffic laws + few-shot examples (from Phase 1).

    Returns:
        GenerationResult with the final scenic_code and attempt metadata.

    Raises:
        GenerationFailed: If all MAX_RETRIES attempts fail.
    """
    errors: List[str] = []
    current_message = build_mega_prompt(user_prompt, context_block)

    for attempt in range(1, MAX_RETRIES + 1):
        logger.info(f"Generation attempt {attempt}/{MAX_RETRIES}")
        try:
            response: ScenicResponse = call_claude(current_message)
            logger.success(f"Generation succeeded on attempt {attempt}")
            return GenerationResult(
                scenic_code=response.scenic_code,
                attempts=attempt,
                errors=errors,
                success=True,
            )

        except (ValueError, Exception) as e:
            error_msg = str(e)
            errors.append(error_msg)
            logger.warning(f"Attempt {attempt} failed: {error_msg}")

            if attempt < MAX_RETRIES:
                # Build a corrective retry prompt with the error context
                current_message = build_retry_prompt(
                    user_prompt=user_prompt,
                    context_block=context_block,
                    error_message=error_msg,
                    attempt=attempt,
                )

    raise GenerationFailed(
        f"All {MAX_RETRIES} generation attempts failed.\n"
        f"Errors:\n" + "\n".join(f"  [{i+1}] {e}" for i, e in enumerate(errors))
    )


if __name__ == "__main__":
    # Smoke test — requires Phase 1 RAG to be set up
    from phase1_rag.rag_retriever import build_context_block

    prompt = "A speeding SUV fails to stop at a school zone crosswalk in light fog"
    ctx = build_context_block(prompt)
    result = generate_scenario(prompt, ctx)
    print(f"Success after {result.attempts} attempt(s):\n{result.scenic_code}")
