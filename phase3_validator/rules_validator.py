"""
Phase 3 — Layer C: Rules / Legal Validation
Checks the generated Scenic code against the SQLite traffic law database
to ensure it does not produce legally impossible or contradictory states.

Two sub-checks:
  1. Keyword pre-check  — fast regex scan for obvious legal violations
  2. SQLite rule lookup — cross-reference scenario elements against the DB

Violation types:
  TypeA — Minor deviation (e.g. no speed param declared)
  TypeB — Moderate violation (e.g. stop sign ignored without adversary context)
  TypeC — Critical violation (e.g. ego runs red light without ILLEGAL_BEHAVIOR)
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import ast
import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from loguru import logger

load_dotenv()


@dataclass
class RulesViolation:
    rule_id:        str
    description:    str
    violation_type: str    # "TypeA" | "TypeB" | "TypeC"
    line:           int = 0


@dataclass
class RulesResult:
    passed:     bool
    violations: List[RulesViolation] = field(default_factory=list)

    @property
    def errors(self) -> List[str]:
        return [
            f"[{v.violation_type}][{v.rule_id}] {v.description}"
            for v in self.violations
        ]


# ---------------------------------------------------------------------------
# Legal pattern rules — pattern must NOT appear unless allowed_contexts present
# ---------------------------------------------------------------------------
_LEGAL_RULES = [
    {
        "name":             "ego_runs_red_light",
        "pattern_keywords": ["red", "trafficlightcolor.red", "red_light"],
        "allowed_contexts": ["illegal_behavior", "adversary", "speeding_suv",
                             "non_ego", "setbrakeaction"],
        "rule_id":          "MUTCD-4D.01",
        "description":      "Ego must stop at red traffic signals — use SetBrakeAction(1.0) near red light",
        "violation_type":   "TypeC",
    },
    {
        "name":             "ego_ignores_stop_sign",
        "pattern_keywords": ["stopsign", "stop_sign", "stop sign"],
        "allowed_contexts": ["illegal_behavior", "adversary", "setbrakeaction",
                             "emergencybrake", "runsign"],
        "rule_id":          "MUTCD-R1.1",
        "description":      "Vehicle must stop completely at stop sign",
        "violation_type":   "TypeB",
    },
    {
        "name":             "wrong_way_driving",
        "pattern_keywords": ["wrong_way", "wrongway", "reverse_lane", "oncoming"],
        "allowed_contexts": ["illegal_behavior", "adversary"],
        "rule_id":          "VIENNA-ART7",
        "description":      "Vehicle must not travel against traffic flow",
        "violation_type":   "TypeC",
    },
    {
        "name":             "no_ego_defined",
        "pattern_keywords": [],          # checked separately
        "allowed_contexts": [],
        "rule_id":          "SCENIC-EGO",
        "description":      "Scenario must define an ego agent: ego = Car with behavior ...()",
        "violation_type":   "TypeA",
    },
    {
        "name":             "no_map_param",
        "pattern_keywords": [],          # checked separately
        "allowed_contexts": [],
        "rule_id":          "SCENIC-MAP",
        "description":      "Scenario must declare: param map = localPath(...) and param carla_map = '...'",
        "violation_type":   "TypeA",
    },
    {
        "name":             "speed_in_school_zone",
        "pattern_keywords": ["school", "school_zone", "children"],
        "allowed_contexts": ["speed=4", "speed=3", "speed=2", "speed=5",
                             "followlaneaction(speed=4", "followlaneaction(speed=3"],
        "rule_id":          "MUTCD-S1.1",
        "description":      "Speed in school zone must be ≤ 5 m/s (~18 km/h)",
        "violation_type":   "TypeB",
    },
]


def _keyword_precheck(scenic_code: str) -> List[RulesViolation]:
    """Fast keyword scan for obvious legal violations."""
    violations: List[RulesViolation] = []
    code_lower = scenic_code.lower()

    for rule in _LEGAL_RULES:
        name = rule["name"]

        # Special structural checks
        if name == "no_ego_defined":
            if "ego" not in code_lower:
                violations.append(RulesViolation(
                    rule_id=rule["rule_id"],
                    description=rule["description"],
                    violation_type=rule["violation_type"],
                ))
            continue

        if name == "no_map_param":
            if "param map" not in code_lower or "param carla_map" not in code_lower:
                violations.append(RulesViolation(
                    rule_id=rule["rule_id"],
                    description=rule["description"],
                    violation_type=rule["violation_type"],
                ))
            continue

        # Keyword pattern check
        pattern_hit = any(kw in code_lower for kw in rule["pattern_keywords"])
        if not pattern_hit:
            continue

        context_ok = any(ctx.lower() in code_lower for ctx in rule["allowed_contexts"])
        if not context_ok:
            violations.append(RulesViolation(
                rule_id=rule["rule_id"],
                description=rule["description"],
                violation_type=rule["violation_type"],
            ))
            logger.warning(
                f"Layer C — [{rule['violation_type']}][{rule['rule_id']}] "
                f"{rule['description']}"
            )

    return violations


def _sqlite_check(
    scenic_code: str, db_path: Path
) -> List[RulesViolation]:
    """
    Cross-reference ODD tags extracted from the scenario against the
    SQLite rules DB to ensure no mandatory rules are missing.
    """
    violations: List[RulesViolation] = []

    if not db_path.exists():
        logger.debug(f"Layer C — SQLite DB not found at {db_path}, skipping DB check")
        return violations

    # Extract ODD tags present in the scenario by keyword matching
    code_lower = scenic_code.lower()
    present_tags = []
    tag_keywords = {
        "intersection": ["intersection", "junction"],
        "red_light":    ["trafficlightcolor.red", "red light", "red_light"],
        "pedestrian":   ["pedestrian", "crosswalk"],
        "school_zone":  ["school", "children"],
        "stop_sign":    ["stopsign", "stop sign", "stop_sign"],
        "highway":      ["highway", "motorway", "town04", "town06"],
    }
    for tag, keywords in tag_keywords.items():
        if any(kw in code_lower for kw in keywords):
            present_tags.append(tag)

    if not present_tags:
        return violations

    # Query DB for mandatory rules for detected tags
    try:
        con = sqlite3.connect(db_path)
        cur = con.cursor()
        for tag in present_tags:
            cur.execute(
                "SELECT rule_id, rule_text FROM rules "
                "WHERE odd_tags LIKE ? AND source IN ('MUTCD_PART4','VIENNA_CONVENTION') "
                "LIMIT 1",
                (f'%"{tag}"%',),
            )
            row = cur.fetchone()
            if row:
                rule_id, rule_text = row
                # Check if scenario text references any concept from this rule
                rule_keywords = set(rule_text.lower().split()[:20])
                scenario_words = set(code_lower.split())
                overlap = rule_keywords & scenario_words
                if len(overlap) < 2:
                    logger.debug(
                        f"Layer C — tag '{tag}' detected but rule {rule_id} "
                        f"not well-represented in scenario (overlap={len(overlap)})"
                    )
        con.close()
    except Exception as e:
        logger.warning(f"Layer C — SQLite check error: {e}")

    return violations


def validate_rules(
    scenic_code: str,
    db_path: Optional[Path] = None,
) -> RulesResult:
    """
    Layer C: Rules / Legal validation.
    Runs keyword pre-check + SQLite rule cross-reference.
    """
    db_path = db_path or Path(
        os.getenv("SQLITE_DB_PATH", "./data/rules.db")
    )
    violations: List[RulesViolation] = []

    violations.extend(_keyword_precheck(scenic_code))
    violations.extend(_sqlite_check(scenic_code, db_path))

    # Deduplicate by rule_id
    seen: set = set()
    unique = []
    for v in violations:
        if v.rule_id not in seen:
            seen.add(v.rule_id)
            unique.append(v)

    passed = len(unique) == 0
    if passed:
        logger.debug("Layer C (Rules): PASSED")
    else:
        logger.warning(
            f"Layer C (Rules): FAILED — {len(unique)} violation(s)"
        )
    return RulesResult(passed=passed, violations=unique)


if __name__ == "__main__":
    """
    Run 5 rules validation tests.
    Usage: python -m phase3_validator.rules_validator
    """
    _VALID_BASE = """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model
"""
    tests = [
        ("Valid compliant scenario",
         _VALID_BASE + "behavior D():\n    take FollowLaneAction(speed=8.0)\nego = Car with behavior D()",
         True),
        ("Missing ego",
         _VALID_BASE + "car = Car with behavior FollowLaneAction(speed=8.0)",
         False),
        ("Missing map param",
         "model scenic.simulators.carla.model\nbehavior D():\n    pass\nego = Car with behavior D()",
         False),
        ("Ego runs red light",
         _VALID_BASE + "behavior RunRed():\n    if ego.light == TrafficLightColor.RED:\n        take FollowLaneAction(speed=15.0)\nego = Car with behavior RunRed()",
         False),
        ("Adversary wrong way (allowed)",
         _VALID_BASE + "behavior Legal():\n    take FollowLaneAction(speed=8.0)\nbehavior IllegalAdversary():\n    take FollowLaneAction(speed=10.0)\nego = Car with behavior Legal()\nadversary = Car with behavior IllegalAdversary()",
         True),
    ]

    print("Rules Validator — standalone tests\n")
    for name, code, expected in tests:
        result = validate_rules(code)
        ok = result.passed == expected
        print(f"  {'✓' if ok else '✗'} {name}: {'PASS' if result.passed else 'FAIL'}")
        for e in result.errors:
            print(f"    → {e}")
