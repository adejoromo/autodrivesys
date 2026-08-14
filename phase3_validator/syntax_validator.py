"""
Phase 3 — Layer A: Syntax Validation
Runs the generated Scenic code through Python's compile() to catch
SyntaxError and IndentationError before any execution.

Scenic 2.x is a Python superset, so Python's compiler catches most
low-level syntax issues. This is the cheapest and fastest check.
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from loguru import logger


@dataclass
class SyntaxResult:
    passed: bool
    errors: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Scenic-specific syntax patterns that Python compile() won't catch
# ---------------------------------------------------------------------------
_SCENIC_SYNTAX_RULES = [
    # behavior body must not use plain Python def syntax
    (
        r"def\s+\w+\s*\(.*\)\s*:",
        "Use 'behavior Name():' not 'def Name():' for Scenic behaviors",
    ),
    # take must be followed by an action, not an assignment
    (
        r"\btake\s*=",
        "'take' is a Scenic keyword, not a variable name",
    ),
    # param must be at top level
    (
        r"^\s{4,}param\s+",
        "'param' declarations must be at top level, not inside a behavior",
    ),
]


def _check_scenic_patterns(scenic_code: str) -> List[str]:
    """
    Check for Scenic-specific syntax errors that Python compile() misses.
    Returns a list of error messages.
    """
    errors: List[str] = []
    lines = scenic_code.splitlines()

    for pattern, message in _SCENIC_SYNTAX_RULES:
        for lineno, line in enumerate(lines, 1):
            if re.search(pattern, line):
                errors.append(f"Scenic syntax error at line {lineno}: {message}\n  → {line.strip()}")

    return errors


def _preprocess_scenic(scenic_code: str) -> str:
    """
    Replace Scenic-specific syntax that Python's compile() cannot parse
    with valid Python equivalents for syntax checking purposes only.
    This does NOT change the semantic meaning — it just allows compile()
    to check indentation and general structure.
    """
    import re
    code = scenic_code

    # localPath('...') → '...'
    code = re.sub(r"localPath\((['\"][^'\"]*['\"])\)", r"\1", code)

    # model scenic.simulators.carla.model → pass
    code = re.sub(r"^model\s+[\w.]+$", "pass", code, flags=re.MULTILINE)

    # behavior Name(): → def Name():
    code = re.sub(r"^(\s*)behavior\s+(\w+)\s*\((.*?)\)\s*:", r"\1def \2(\3):", code, flags=re.MULTILINE)

    # take <expr> → pass  (keep indentation intact)
    code = re.sub(r"^(\s*)take\s+.+$", r"\1pass  # take", code, flags=re.MULTILINE)

    # do <expr> for ... → pass
    code = re.sub(r"^(\s*)do\s+.+$", r"\1pass  # do", code, flags=re.MULTILINE)

    # withinDistanceToTrafficLight(...) → True
    code = re.sub(r"withinDistanceTo\w+\([^)]*\)", "True", code)

    # currentTrafficLightColor(...) → 'RED'
    code = re.sub(r"current\w+\([^)]*\)", "'RED'", code)

    # TrafficLightColor.RED → 'RED'
    code = re.sub(r"TrafficLightColor\.\w+", "'RED'", code)

    # ego = Car with behavior X() → ego = None
    code = re.sub(r"^(\s*\w+)\s*=\s*(Car|Pedestrian|Bicycle|Truck)\b.*$",
                  r"\1 = None", code, flags=re.MULTILINE)

    # ped = Pedestrian on crosswalk → ped = None
    code = re.sub(r"^(\s*\w+)\s*=\s*\w+\s+(on|at|in|following|ahead|behind)\b.*$",
                  r"\1 = None", code, flags=re.MULTILINE)

    # require ... → pass
    code = re.sub(r"^\s*require\s+.+$", "pass", code, flags=re.MULTILINE)

    # param x = ... → x = ...
    code = re.sub(r"^(\s*)param\s+(\w+)\s*=\s*(.+)$", r"\1\2 = \3", code, flags=re.MULTILINE)

    return code


def validate_syntax(scenic_code: str) -> SyntaxResult:
    """
    Layer A: Syntax validation.

    Two sub-checks:
      1. Python compile() — catches SyntaxError, IndentationError
      2. Scenic pattern checks — catches Scenic-specific misuse

    Returns SyntaxResult. Error messages are formatted to feed directly
    back into the Phase 2 retry prompt.
    """
    errors: List[str] = []

    # Pre-process Scenic-specific syntax before Python compile()
    python_code = _preprocess_scenic(scenic_code)

    # --- Sub-check 1: Python compile on pre-processed code ---
    try:
        compile(python_code, "<scenic_generated>", "exec")
    except SyntaxError as e:
        msg = (
            f"SyntaxError at line {e.lineno}: {e.msg}"
            + (f" — '{e.text.strip()}'" if e.text else "")
        )
        errors.append(msg)
        logger.warning(f"Layer A — SyntaxError: {msg}")
    except IndentationError as e:
        msg = f"IndentationError at line {e.lineno}: {e.msg}"
        errors.append(msg)
        logger.warning(f"Layer A — IndentationError: {msg}")
    except Exception as e:
        msg = f"Compile error: {type(e).__name__}: {e}"
        errors.append(msg)
        logger.warning(f"Layer A — {msg}")

    # --- Sub-check 2: Scenic-specific patterns ---
    scenic_errors = _check_scenic_patterns(scenic_code)
    errors.extend(scenic_errors)

    passed = len(errors) == 0
    if passed:
        logger.debug("Layer A (Syntax): PASSED")
    else:
        logger.warning(f"Layer A (Syntax): FAILED — {len(errors)} error(s)")

    return SyntaxResult(passed=passed, errors=errors)


if __name__ == "__main__":
    # 10 test scenarios for Layer A (Syntax Validation)
    # 5 should PASS, 5 should FAIL

    tests = [
        # ---- EXPECTED PASS ----
        (
            "Valid red-light stop",
            """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model
behavior StopAtRed():
    while True:
        if withinDistanceToTrafficLight(self, 30):
            take SetBrakeAction(1.0)
        else:
            take FollowLaneAction(speed=8.0)
ego = Car with behavior StopAtRed()
""",
            True,
        ),
        (
            "Valid pedestrian yield",
            """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model
behavior Yield():
    while True:
        if withinDistanceToAnyObjs(self, 15):
            take SetBrakeAction(0.8)
        else:
            take FollowLaneAction(speed=6.0)
ego = Car with behavior Yield()
ped = Pedestrian on crosswalk
""",
            True,
        ),
        (
            "Valid fog scenario",
            """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model
behavior FogDrive():
    while True:
        take FollowLaneAction(speed=5.0)
ego = Car with behavior FogDrive()
lead = Car ahead of ego by Range(20, 40), with behavior FollowLaneAction(speed=5.0)
""",
            True,
        ),
        (
            "Valid emergency pull-over",
            """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model
behavior PullOver():
    while not withinDistanceToAnyObjs(self, 40):
        take FollowLaneAction(speed=10.0)
    take SetBrakeAction(1.0)
ego = Car with behavior PullOver()
emergency = Car following roadDirection for Range(50, 80), with behavior FollowLaneAction(speed=20.0)
""",
            True,
        ),
        (
            "Valid school zone",
            """\
param map = localPath('../maps/Town05.xodr')
param carla_map = 'Town05'
model scenic.simulators.carla.model
behavior SlowDown():
    while True:
        take FollowLaneAction(speed=4.0)
ego = Car with behavior SlowDown()
child1 = Pedestrian on sidewalk
child2 = Pedestrian on sidewalk
""",
            True,
        ),
        # ---- EXPECTED FAIL ----
        (
            "Missing closing parenthesis",
            """\
param map = localPath('../maps/Town03.xodr'
param carla_map = 'Town03'
model scenic.simulators.carla.model
ego = Car with behavior FollowLaneAction(speed=8.0)
""",
            False,
        ),
        (
            "Bad indentation inside behavior",
            """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model
behavior Bad():
while True:
        take FollowLaneAction(speed=8.0)
ego = Car with behavior Bad()
""",
            False,
        ),
        (
            "Unclosed string literal",
            """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03
model scenic.simulators.carla.model
ego = Car with behavior FollowLaneAction(speed=8.0)
""",
            False,
        ),
        (
            "def instead of behavior keyword",
            """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model
def Drive():
    while True:
        take FollowLaneAction(speed=8.0)
ego = Car with behavior Drive()
""",
            False,
        ),
        (
            "take used as variable name",
            """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model
behavior Bad():
    take = 5
ego = Car with behavior Bad()
""",
            False,
        ),
    ]

    print("=" * 65)
    print("Phase 3 — Layer A: Syntax Validation — 10 Test Scenarios")
    print("=" * 65)
    passed_count = 0
    for i, (name, code, expected) in enumerate(tests, 1):
        result = validate_syntax(code)
        ok = result.passed == expected
        status = "✓ CORRECT" if ok else "✗ WRONG"
        if ok:
            passed_count += 1
        print(f"\n[{i:02d}] {name}")
        print(f"     Expected: {'PASS' if expected else 'FAIL'} | "
              f"Got: {'PASS' if result.passed else 'FAIL'} | {status}")
        if result.errors:
            for e in result.errors:
                print(f"     Error: {e}")

    print(f"\n{'=' * 65}")
    print(f"Results: {passed_count}/10 correct")
    print("=" * 65)
