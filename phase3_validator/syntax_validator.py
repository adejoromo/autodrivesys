"""
Phase 3 — Week 5 (Layer A: Syntax Validation)
Runs the generated Scenic code through Python's compile() to catch
SyntaxError and IndentationError before any execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from loguru import logger


@dataclass
class SyntaxResult:
    passed: bool
    errors: List[str]


def validate_syntax(scenic_code: str) -> SyntaxResult:
    """
    Attempt to compile the Scenic code as Python source.
    Scenic is a superset of Python, so Python's compiler catches
    most low-level syntax issues.

    Returns a SyntaxResult with passed=True if no errors found.
    The error message is formatted to be fed directly back into
    the Phase 2 retry prompt.

    TODO (Week 5): Also invoke the Scenic compiler CLI if installed:
        subprocess.run(["scenic", "--no-run", scenario_file], capture_output=True)
    """
    errors: List[str] = []

    try:
        compile(scenic_code, "<scenic_generated>", "exec")
    except SyntaxError as e:
        msg = f"SyntaxError at line {e.lineno}: {e.msg} — '{e.text}'"
        errors.append(msg)
        logger.warning(f"Syntax validation failed: {msg}")
    except IndentationError as e:
        msg = f"IndentationError at line {e.lineno}: {e.msg}"
        errors.append(msg)
        logger.warning(f"Indentation validation failed: {msg}")
    except Exception as e:
        msg = f"Unexpected compile error: {type(e).__name__}: {e}"
        errors.append(msg)
        logger.warning(msg)

    passed = len(errors) == 0
    if passed:
        logger.debug("Syntax validation: PASSED")
    return SyntaxResult(passed=passed, errors=errors)
