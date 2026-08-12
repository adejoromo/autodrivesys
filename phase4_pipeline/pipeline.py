"""
Phase 4 — Week 8
Full end-to-end pipeline: RAG → Generate → Validate → Log.
Entry point for the entire system.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mlflow
from dotenv import load_dotenv
from loguru import logger

from phase1_rag.rag_retriever import build_context_block
from phase2_generator.retry_loop import GenerationFailed, GenerationResult, generate_scenario
from phase3_validator.validator import ValidationReport, validate_scenario

load_dotenv()

MLFLOW_EXPERIMENT = "autodrivesys_pipeline"


@dataclass
class PipelineResult:
    prompt: str
    context_block: str
    scenic_code: Optional[str]
    generation: Optional[GenerationResult]
    validation: Optional[ValidationReport]
    success: bool
    failure_reason: Optional[str] = None


def run_pipeline(prompt: str, db_path: Optional[Path] = None) -> PipelineResult:
    """
    Full pipeline run for a single natural-language prompt.

    Steps:
      1. RAG retrieval  → context_block
      2. Generation     → scenic_code  (with retry loop)
      3. Validation     → ValidationReport
      4. MLflow logging

    Returns a PipelineResult regardless of success/failure.
    """
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "./logs/mlflow"))
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run():
        mlflow.log_param("prompt", prompt)

        # ----------------------------------------------------------------
        # Step 1: RAG Retrieval
        # ----------------------------------------------------------------
        logger.info("Step 1/3 — RAG retrieval")
        context_block = build_context_block(prompt)
        mlflow.log_text(context_block, "rag_context.txt")

        # ----------------------------------------------------------------
        # Step 2: Generation with Retry Loop
        # ----------------------------------------------------------------
        logger.info("Step 2/3 — Scenario generation")
        generation: Optional[GenerationResult] = None
        scenic_code: Optional[str] = None

        try:
            generation = generate_scenario(prompt, context_block)
            scenic_code = generation.scenic_code
            mlflow.log_metric("generation_attempts", generation.attempts)
            mlflow.log_metric("generation_success", 1)
            mlflow.log_text(scenic_code, "generated_scenario.scenic")
        except GenerationFailed as e:
            logger.error(f"Generation failed: {e}")
            mlflow.log_metric("generation_success", 0)
            mlflow.log_text(str(e), "generation_error.txt")
            return PipelineResult(
                prompt=prompt,
                context_block=context_block,
                scenic_code=None,
                generation=None,
                validation=None,
                success=False,
                failure_reason=str(e),
            )

        # ----------------------------------------------------------------
        # Step 3: 3-Layer Validation
        # ----------------------------------------------------------------
        logger.info("Step 3/3 — Static validation")
        validation = validate_scenario(scenic_code, db_path=db_path)

        mlflow.log_metric("validation_passed", int(validation.passed))
        mlflow.log_metric("syntax_passed",  int(validation.syntax.passed))
        mlflow.log_metric("physics_passed", int(validation.physics.passed))
        mlflow.log_metric("rules_passed",   int(validation.rules.passed))
        mlflow.log_metric("error_count",    len(validation.all_errors))

        if validation.all_errors:
            mlflow.log_text("\n".join(validation.all_errors), "validation_errors.txt")

        # ----------------------------------------------------------------
        # Result
        # ----------------------------------------------------------------
        success = validation.passed
        result = PipelineResult(
            prompt=prompt,
            context_block=context_block,
            scenic_code=scenic_code,
            generation=generation,
            validation=validation,
            success=success,
            failure_reason=None if success else "; ".join(validation.all_errors[:3]),
        )

        logger.info(
            f"Pipeline {'SUCCEEDED' if success else 'FAILED'} — "
            f"gen_attempts={generation.attempts}, "
            f"validation={'OK' if success else 'FAIL'}"
        )
        return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AutoDriveSys Pipeline")
    parser.add_argument("--prompt", required=True, help="Natural language scenario description")
    args = parser.parse_args()

    result = run_pipeline(args.prompt)
    if result.success:
        print("\n=== GENERATED SCENIC CODE ===")
        print(result.scenic_code)
    else:
        print(f"\n=== PIPELINE FAILED ===\n{result.failure_reason}")
