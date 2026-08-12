"""
Phase 3 — Week 6 (Layer B: Physics Validation)
AST walker that traverses the generated Scenic code and extracts
numeric assignments, flagging physically impossible values.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from loguru import logger


# ---------------------------------------------------------------------------
# Physics bounds — (min, max) in SI units
# TODO (Week 6): Move these to a config file so they're easy to update
# ---------------------------------------------------------------------------
PHYSICS_BOUNDS: Dict[str, Tuple[float, float]] = {
    # speed in m/s  (0 – 200 km/h)
    "speed":              (0.0,  55.6),
    # distance / following gap in metres
    "distance":           (0.0, 500.0),
    # time-to-collision in seconds
    "ttc":                (0.0,  60.0),
    "time_to_collision":  (0.0,  60.0),
    # acceleration in m/s²  (-15 g to +15 g)
    "acceleration":      (-150.0, 150.0),
    # heading / angle in degrees
    "heading":            (0.0, 360.0),
}


@dataclass
class PhysicsViolation:
    variable: str
    value: float
    reason: str


@dataclass
class PhysicsResult:
    passed: bool
    violations: List[PhysicsViolation] = field(default_factory=list)

    @property
    def errors(self) -> List[str]:
        return [v.reason for v in self.violations]


class _PhysicsWalker(ast.NodeVisitor):
    """
    Walks the AST and checks every simple assignment of the form:
        name = <numeric literal>
    against PHYSICS_BOUNDS.
    """

    def __init__(self) -> None:
        self.violations: List[PhysicsViolation] = []

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                var_name = target.id.lower()
                value = self._extract_number(node.value)
                if value is not None:
                    self._check_bounds(var_name, value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name) and node.value is not None:
            var_name = node.target.id.lower()
            value = self._extract_number(node.value)
            if value is not None:
                self._check_bounds(var_name, value)
        self.generic_visit(node)

    def _extract_number(self, node: ast.expr) -> float | None:
        """Return a float from a numeric literal or unary minus node."""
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

    def _check_bounds(self, var_name: str, value: float) -> None:
        for key, (lo, hi) in PHYSICS_BOUNDS.items():
            if key in var_name:
                if not (lo <= value <= hi):
                    reason = (
                        f"Physics violation: '{var_name}' = {value} "
                        f"is outside plausible range [{lo}, {hi}]"
                    )
                    self.violations.append(
                        PhysicsViolation(variable=var_name, value=value, reason=reason)
                    )
                    logger.warning(reason)
                break


def validate_physics(scenic_code: str) -> PhysicsResult:
    """
    Parse the Scenic code as Python AST and walk it for physics violations.
    Must be called after syntax validation passes.
    """
    try:
        tree = ast.parse(scenic_code)
    except SyntaxError as e:
        # Should not reach here if syntax_validator ran first
        return PhysicsResult(
            passed=False,
            violations=[
                PhysicsViolation(
                    variable="<parse>",
                    value=0.0,
                    reason=f"AST parse failed (run syntax validator first): {e}",
                )
            ],
        )

    walker = _PhysicsWalker()
    walker.visit(tree)

    passed = len(walker.violations) == 0
    if passed:
        logger.debug("Physics validation: PASSED")
    return PhysicsResult(passed=passed, violations=walker.violations)
