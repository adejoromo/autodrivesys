"""
Phase 3 — Unified validate_scenario() entry point.
Runs all three layers in sequence: Syntax → Physics → Rules.

Short-circuit logic:
  - If Layer A (Syntax) fails → skip B and C (code is unparseable)
  - If Layer B or C fail → report all errors, return FAILED

The error list is formatted to feed directly back into the Phase 2
retry prompt so GPT-4o can self-correct on the next attempt.
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from loguru import logger

from phase3_validator.syntax_validator  import SyntaxResult,  validate_syntax
from phase3_validator.physics_validator import PhysicsResult, validate_physics
from phase3_validator.rules_validator   import RulesResult,   validate_rules

load_dotenv()


@dataclass
class ValidationReport:
    passed:     bool
    syntax:     SyntaxResult
    physics:    PhysicsResult
    rules:      RulesResult
    all_errors: List[str] = field(default_factory=list)

    def summary(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        return (
            f"Validation {status} | "
            f"LayerA={'OK' if self.syntax.passed  else 'FAIL'} | "
            f"LayerB={'OK' if self.physics.passed else 'FAIL'} | "
            f"LayerC={'OK' if self.rules.passed   else 'FAIL'} | "
            f"Errors: {len(self.all_errors)}"
        )

    def retry_feedback(self) -> str:
        """
        Format errors as a concise feedback block for the Phase 2 retry prompt.
        Tells the model exactly what to fix.
        """
        if not self.all_errors:
            return ""
        lines = ["The generated Scenic code failed validation:"]
        for i, err in enumerate(self.all_errors, 1):
            lines.append(f"  {i}. {err}")
        lines.append("Fix all listed issues before responding.")
        return "\n".join(lines)


def validate_scenario(
    scenic_code: str,
    db_path: Optional[Path] = None,
) -> ValidationReport:
    """
    Run the 3-layer static validation pipeline.

    Args:
        scenic_code: Generated Scenic 2.x code string.
        db_path:     Override SQLite DB path (uses SQLITE_DB_PATH env var by default).

    Returns:
        ValidationReport with per-layer results and a flat error list.
    """
    db_path = db_path or Path(os.getenv("SQLITE_DB_PATH", "./data/rules.db"))
    all_errors: List[str] = []

    # -----------------------------------------------------------------------
    # Layer A: Syntax
    # -----------------------------------------------------------------------
    syntax_result = validate_syntax(scenic_code)
    all_errors.extend(syntax_result.errors)

    if not syntax_result.passed:
        logger.warning("Short-circuiting at Layer A — syntax errors present")
        dummy_physics = PhysicsResult(passed=False)
        dummy_rules   = RulesResult(passed=False)
        return ValidationReport(
            passed=False,
            syntax=syntax_result,
            physics=dummy_physics,
            rules=dummy_rules,
            all_errors=all_errors,
        )

    # -----------------------------------------------------------------------
    # Layer B: Physics
    # -----------------------------------------------------------------------
    physics_result = validate_physics(scenic_code)
    all_errors.extend(physics_result.errors)

    # -----------------------------------------------------------------------
    # Layer C: Rules
    # -----------------------------------------------------------------------
    rules_result = validate_rules(scenic_code, db_path=db_path)
    all_errors.extend(rules_result.errors)

    # -----------------------------------------------------------------------
    # Final result
    # -----------------------------------------------------------------------
    passed = syntax_result.passed and physics_result.passed and rules_result.passed
    report = ValidationReport(
        passed=passed,
        syntax=syntax_result,
        physics=physics_result,
        rules=rules_result,
        all_errors=all_errors,
    )
    logger.info(report.summary())
    return report


if __name__ == "__main__":
    # Live test — generate a scenario with Phase 2 then validate it
    sys.path.insert(0, ".")
    from dotenv import load_dotenv
    load_dotenv(".env")

    from phase1_rag.rag_retriever import build_context_block
    from phase2_generator.retry_loop import generate_scenario

    prompt = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "Ego vehicle approaches a red traffic light at an urban intersection and stops correctly"
    )

    print(f"Prompt: {prompt}\n")

    ctx    = build_context_block(prompt, k=3, include_few_shot=True)
    result = generate_scenario(prompt, ctx)

    print("=== GENERATED SCENIC CODE ===")
    print(result.scenic_code)
    print()

    report = validate_scenario(result.scenic_code)
    print("=== VALIDATION REPORT ===")
    print(report.summary())

    if report.all_errors:
        print("\nErrors:")
        for err in report.all_errors:
            print(f"  - {err}")
    else:
        print("\nAll layers passed — scenario is valid.")
