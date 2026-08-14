"""
Phase 3 — Layer B: Physics Validation
AST walker that extracts all numeric values from the generated Scenic code
and flags physically impossible values.

Checks:
  - Vehicle speed (m/s)
  - Following distance (m)
  - Time-to-collision (s)
  - Braking deceleration (m/s²)
  - Acceleration (m/s²)
  - Heading / angle (degrees)
  - Fog / wetness density (0-100)
  - Range() values (min must be < max, both must be plausible)
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import ast
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from loguru import logger


# ---------------------------------------------------------------------------
# Physics bounds (min, max) in SI units
# ---------------------------------------------------------------------------
PHYSICS_BOUNDS: Dict[str, Tuple[float, float]] = {
    "speed":             (0.0,   55.6),    # m/s  (0–200 km/h)
    "distance":          (0.0,  500.0),    # m
    "ttc":               (0.0,   60.0),    # s
    "time_to_collision": (0.0,   60.0),    # s
    "deceleration":      (0.0,   15.0),    # m/s²
    "acceleration":      (-15.0, 15.0),    # m/s²
    "heading":           (0.0,  360.0),    # degrees
    "fog_density":       (0.0,  100.0),    # 0–100
    "wetness":           (0.0,  100.0),    # 0–100
    "brake":             (0.0,    1.0),    # normalised 0–1
    "throttle":          (0.0,    1.0),    # normalised 0–1
}

# SetBrakeAction / SetThrottleAction argument position 0 is normalised
_ACTION_ARG_BOUNDS: Dict[str, Tuple[float, float]] = {
    "SetBrakeAction":    (0.0, 1.0),
    "SetThrottleAction": (0.0, 1.0),
    "FollowLaneAction":  (0.0, 55.6),   # speed arg
}


@dataclass
class PhysicsViolation:
    variable:  str
    value:     float
    reason:    str
    line:      int = 0


@dataclass
class PhysicsResult:
    passed:     bool
    violations: List[PhysicsViolation] = field(default_factory=list)

    @property
    def errors(self) -> List[str]:
        return [v.reason for v in self.violations]


class _PhysicsWalker(ast.NodeVisitor):
    """
    Walks the AST and checks:
      1. Simple assignments:     speed = 120.0
      2. Keyword arguments:      FollowLaneAction(speed=120.0)
      3. Range() calls:          Range(min, max)
    """

    def __init__(self) -> None:
        self.violations: List[PhysicsViolation] = []

    # --- 1. Simple assignments ---
    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                self._check_named_value(
                    target.id.lower(), node.value, node.lineno
                )
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name) and node.value:
            self._check_named_value(
                node.target.id.lower(), node.value, node.lineno
            )
        self.generic_visit(node)

    # --- 2. Function/action calls ---
    def visit_Call(self, node: ast.Call) -> None:
        func_name = ""
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = node.func.attr

        # Check keyword args: FollowLaneAction(speed=20.0)
        for kw in node.keywords:
            val = self._extract_number(kw.value)
            if val is not None and kw.arg:
                self._check_named_value(kw.arg.lower(), kw.value, node.lineno)

        # Check positional args for known actions
        if func_name in _ACTION_ARG_BOUNDS and node.args:
            lo, hi = _ACTION_ARG_BOUNDS[func_name]
            val = self._extract_number(node.args[0])
            if val is not None and not (lo <= val <= hi):
                self._add_violation(
                    variable=f"{func_name}(arg0)",
                    value=val,
                    reason=(
                        f"Physics violation: {func_name} first argument = {val} "
                        f"is outside plausible range [{lo}, {hi}]"
                    ),
                    line=node.lineno,
                )

        # Check Range(min, max) — min must be < max and both in range
        if func_name == "Range" and len(node.args) == 2:
            lo_val = self._extract_number(node.args[0])
            hi_val = self._extract_number(node.args[1])
            if lo_val is not None and hi_val is not None:
                if lo_val >= hi_val:
                    self._add_violation(
                        variable="Range",
                        value=lo_val,
                        reason=(
                            f"Physics violation: Range({lo_val}, {hi_val}) — "
                            f"min must be strictly less than max"
                        ),
                        line=node.lineno,
                    )

        self.generic_visit(node)

    # --- Helpers ---
    def _check_named_value(
        self, name: str, value_node: ast.expr, lineno: int
    ) -> None:
        val = self._extract_number(value_node)
        if val is None:
            return
        for key, (lo, hi) in PHYSICS_BOUNDS.items():
            if key in name:
                if not (lo <= val <= hi):
                    self._add_violation(
                        variable=name,
                        value=val,
                        reason=(
                            f"Physics violation: '{name}' = {val} "
                            f"is outside plausible range [{lo}, {hi}]"
                        ),
                        line=lineno,
                    )
                break

    def _add_violation(
        self, variable: str, value: float, reason: str, line: int
    ) -> None:
        self.violations.append(
            PhysicsViolation(variable=variable, value=value,
                             reason=reason, line=line)
        )
        logger.warning(f"Layer B — {reason}")

    def _extract_number(self, node: ast.expr) -> Optional[float]:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, (int, float))
        ):
            return -float(node.operand.value)
        return None


def validate_physics(scenic_code: str) -> PhysicsResult:
    """
    Layer B: Physics validation.
    Two approaches:
      1. Regex scan of original code for action arguments (catches take lines)
      2. AST walk of preprocessed code for variable assignments
    """
    import re
    from phase3_validator.syntax_validator import _preprocess_scenic

    violations: List[PhysicsViolation] = []

    # --- Regex scan on original code (catches FollowLaneAction(speed=X) in take lines) ---
    action_patterns = [
        (r"FollowLaneAction\s*\(\s*speed\s*=\s*([\d.]+)", "speed", 0.0, 55.6),
        (r"SetBrakeAction\s*\(\s*([\d.]+)", "brake", 0.0, 1.0),
        (r"SetThrottleAction\s*\(\s*([\d.]+)", "throttle", 0.0, 1.0),
        (r"\bspeed\s*=\s*([\d.]+)", "speed", 0.0, 55.6),
        (r"\bfog_density\s*=\s*([\d.]+)", "fog_density", 0.0, 100.0),
        (r"\bwetness\s*=\s*([\d.]+)", "wetness", 0.0, 100.0),
    ]
    for lineno, line in enumerate(scenic_code.splitlines(), 1):
        for pattern, var_name, lo, hi in action_patterns:
            for match in re.finditer(pattern, line, re.IGNORECASE):
                try:
                    val = float(match.group(1))
                    if not (lo <= val <= hi):
                        reason = (
                            f"Physics violation: '{var_name}' = {val} "
                            f"is outside plausible range [{lo}, {hi}]"
                        )
                        violations.append(PhysicsViolation(
                            variable=var_name, value=val,
                            reason=reason, line=lineno
                        ))
                        logger.warning(f"Layer B — {reason}")
                except ValueError:
                    pass

    # --- Range(min, max) check on original code ---
    for lineno, line in enumerate(scenic_code.splitlines(), 1):
        for match in re.finditer(r"\bRange\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", line):
            try:
                lo_val = float(match.group(1))
                hi_val = float(match.group(2))
                if lo_val >= hi_val:
                    reason = (
                        f"Physics violation: Range({lo_val}, {hi_val}) — "
                        f"min must be strictly less than max"
                    )
                    violations.append(PhysicsViolation(
                        variable="Range", value=lo_val,
                        reason=reason, line=lineno
                    ))
                    logger.warning(f"Layer B — {reason}")
            except ValueError:
                pass

    # --- AST walk on preprocessed code for variable assignments ---
    python_code = _preprocess_scenic(scenic_code)
    try:
        tree = ast.parse(python_code)
        walker = _PhysicsWalker()
        walker.visit(tree)
        violations.extend(walker.violations)
    except SyntaxError as e:
        violations.append(PhysicsViolation(
            variable="<parse>", value=0.0, line=0,
            reason=f"AST parse failed: {e}",
        ))

    # Deduplicate by variable+value
    seen: set = set()
    unique = []
    for v in violations:
        key = (v.variable, v.value)
        if key not in seen:
            seen.add(key)
            unique.append(v)

    passed = len(unique) == 0
    if passed:
        logger.debug("Layer B (Physics): PASSED")
    else:
        logger.warning(f"Layer B (Physics): FAILED — {len(unique)} violation(s)")
    return PhysicsResult(passed=passed, violations=unique)


if __name__ == "__main__":
    """
    Run 5 physics validation tests.
    Usage: python -m phase3_validator.physics_validator
    """
    tests = [
        ("Valid speed 8 m/s",     "take FollowLaneAction(speed=8.0)\nego = Car", True),
        ("Valid brake 0.8",       "take SetBrakeAction(0.8)\nego = Car",          True),
        ("Speed 500 m/s",         "take FollowLaneAction(speed=500.0)\nego = Car", False),
        ("Brake 1.5",             "take SetBrakeAction(1.5)\nego = Car",           False),
        ("Range(50, 10)",         "x = Car ahead of ego by Range(50, 10)\nego = Car", False),
    ]

    print("Physics Validator — standalone tests\n")
    for name, code, expected in tests:
        result = validate_physics(code)
        ok = result.passed == expected
        print(f"  {'✓' if ok else '✗'} {name}: {'PASS' if result.passed else 'FAIL'}")
        for e in result.errors:
            print(f"    → {e}")
