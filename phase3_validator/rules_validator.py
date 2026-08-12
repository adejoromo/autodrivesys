"""
Phase 3 — Week 7 (Layer C: Rules / Legal Validation)
Uses ANTLR grammar + SQLite rule DB to check that the generated
scenario does not produce legally impossible or contradictory states.

TODO (Week 7): 
  1. Write the ANTLR grammar file (scenic_rules.g4) under data/grammar/
  2. Generate Python lexer/parser:  antlr4 -Dlanguage=Python3 scenic_rules.g4
  3. Implement the full RulesListener below
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from loguru import logger


@dataclass
class RulesViolation:
    rule_id: str
    description: str
    violation_type: str   # "TypeA" | "TypeB" | "TypeC"


@dataclass
class RulesResult:
    passed: bool
    violations: List[RulesViolation] = field(default_factory=list)

    @property
    def errors(self) -> List[str]:
        return [f"[{v.violation_type}][{v.rule_id}] {v.description}" for v in self.violations]


# ---------------------------------------------------------------------------
# Keyword-based pre-check (stub until ANTLR grammar is ready)
# ---------------------------------------------------------------------------

# Maps a scenario keyword to the rule IDs it must NOT violate
# TODO (Week 7): Replace with full ANTLR parse + rule DB lookup
_ILLEGAL_PATTERN_RULES = {
    "runs_red_light_legally": {
        "pattern_keywords": ["red light", "red_light", "traffic_signal = red"],
        "allowed_contexts": ["ILLEGAL_BEHAVIOR", "non_ego", "adversary"],
        "rule_id": "MUTCD-4D.01",
        "description": "Ego agent must stop at red traffic signal",
        "violation_type": "TypeC",
    },
    "wrong_way_driving": {
        "pattern_keywords": ["wrong_way", "oncoming", "reverse_lane"],
        "allowed_contexts": ["ILLEGAL_BEHAVIOR", "adversary"],
        "rule_id": "VIENNA-ART7",
        "description": "Vehicle must not travel against the flow of traffic",
        "violation_type": "TypeC",
    },
    "ignores_stop_sign": {
        "pattern_keywords": ["stop_sign", "stop sign"],
        "allowed_contexts": ["ILLEGAL_BEHAVIOR", "adversary"],
        "rule_id": "MUTCD-R1.1",
        "description": "Vehicle must stop completely at stop sign",
        "violation_type": "TypeB",
    },
}


def _keyword_precheck(scenic_code: str) -> List[RulesViolation]:
    """
    Fast keyword scan before ANTLR parsing.
    Catches obvious legal violations in generated code.
    """
    violations: List[RulesViolation] = []
    code_lower = scenic_code.lower()

    for check_name, rule in _ILLEGAL_PATTERN_RULES.items():
        pattern_hit = any(kw in code_lower for kw in rule["pattern_keywords"])
        context_ok = any(ctx.lower() in code_lower for ctx in rule["allowed_contexts"])

        if pattern_hit and not context_ok:
            violations.append(
                RulesViolation(
                    rule_id=rule["rule_id"],
                    description=rule["description"],
                    violation_type=rule["violation_type"],
                )
            )
            logger.warning(f"Rules violation [{rule['violation_type']}]: {rule['description']}")

    return violations


def _antlr_check(scenic_code: str) -> List[RulesViolation]:
    """
    Full ANTLR grammar parse.
    TODO (Week 7): Implement after generating lexer/parser from scenic_rules.g4
    
    Steps:
      1. Write scenic_code to a temp file
      2. Run ANTLR-generated parser against it
      3. Walk the parse tree with a custom RulesListener
      4. RulesListener queries SQLite rules DB per construct
      5. Return list of RulesViolation
    """
    logger.debug("ANTLR check: NOT YET IMPLEMENTED — skipping")
    return []


def validate_rules(scenic_code: str, db_path: Path | None = None) -> RulesResult:
    """
    Layer C entry point.
    Runs keyword pre-check + ANTLR grammar check.
    """
    violations: List[RulesViolation] = []

    violations.extend(_keyword_precheck(scenic_code))
    violations.extend(_antlr_check(scenic_code))

    # De-duplicate by rule_id
    seen = set()
    unique_violations = []
    for v in violations:
        if v.rule_id not in seen:
            seen.add(v.rule_id)
            unique_violations.append(v)

    passed = len(unique_violations) == 0
    if passed:
        logger.debug("Rules validation: PASSED")
    return RulesResult(passed=passed, violations=unique_violations)
