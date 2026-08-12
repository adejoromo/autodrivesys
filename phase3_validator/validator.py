"""
Phase 3 — Unified validate_scenario() entry point.
Runs all three layers in order: Syntax → Physics → Rules.
Returns a single ValidationReport.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from loguru import logger

from phase3_validator.syntax_validator import SyntaxResult, validate_syntax
from phase3_validator.physics_validator import PhysicsResult, validate_physics
from phase3_validator.rules_validator import RulesResult, validate_rules


@dataclass
class ValidationReport:
    passed: bool
    syntax: SyntaxResult
    physics: PhysicsResult
    rules: RulesResult
    all_errors: List[str] = field(default_factory=list)

    def summary(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        return (
            f"Validation {status} | "
            f"Syntax={'OK' if self.syntax.passed else 'FAIL'} | "
            f"Physics={'OK' if self.physics.passed else 'FAIL'} | "
            f"Rules={'OK' if self.rules.passed else 'FAIL'} | "
            f"Errors: {len(self.all_errors)}"
        )


def validate_scenario(
    scenic_code: str,
    db_path: Path | None = None,
) -> ValidationReport:
    """
    Run the 3-layer validation pipeline.

    Layers short-circuit: if syntax fails, physics and rules are skipped
    (they require parseable code to operate).

    Returns:
        ValidationReport with per-layer results and a flat error list.
    """
    all_errors: List[str] = []

    # --- Layer A: Syntax ---
    syntax_result = validate_syntax(scenic_code)
    all_errors.extend(syntax_result.errors)

    if not syntax_result.passed:
        logger.warning("Stopping validation at Layer A — syntax errors present")
        # Return early; physics + rules cannot run on broken code
        dummy_physics = PhysicsResult(passed=False, violations=[])
        dummy_rules = RulesResult(passed=False, violations=[])
        return ValidationReport(
            passed=False,
            syntax=syntax_result,
            physics=dummy_physics,
            rules=dummy_rules,
            all_errors=all_errors,
        )

    # --- Layer B: Physics ---
    physics_result = validate_physics(scenic_code)
    all_errors.extend(physics_result.errors)

    # --- Layer C: Rules ---
    rules_result = validate_rules(scenic_code, db_path=db_path)
    all_errors.extend(rules_result.errors)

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
