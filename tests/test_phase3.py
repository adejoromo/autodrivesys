"""Tests for Phase 3: 3-layer static validator."""
import pytest
from phase3_validator.syntax_validator import validate_syntax
from phase3_validator.physics_validator import validate_physics
from phase3_validator.rules_validator import validate_rules
from phase3_validator.validator import validate_scenario

VALID_SCENIC = """\
param map = 'Town03'
ego = Car
speed = 10.0
"""

SYNTAX_BROKEN = """\
ego = Car
  speed = bad indent
"""

PHYSICS_BROKEN = """\
ego = Car
speed = 9999
"""

RULES_BROKEN = """\
# adversary runs red light without ILLEGAL_BEHAVIOR context
ego = Car
traffic_signal = red
"""


# --- Syntax ---
def test_syntax_valid():
    result = validate_syntax(VALID_SCENIC)
    assert result.passed


def test_syntax_broken():
    result = validate_syntax(SYNTAX_BROKEN)
    assert not result.passed
    assert len(result.errors) > 0


# --- Physics ---
def test_physics_valid():
    result = validate_physics(VALID_SCENIC)
    assert result.passed


def test_physics_broken():
    result = validate_physics(PHYSICS_BROKEN)
    assert not result.passed
    assert any("speed" in e.lower() for e in result.errors)


# --- Rules ---
def test_rules_valid():
    result = validate_rules(VALID_SCENIC)
    assert result.passed


def test_rules_broken():
    result = validate_rules(RULES_BROKEN)
    assert not result.passed


# --- Full pipeline ---
def test_validate_scenario_valid():
    report = validate_scenario(VALID_SCENIC)
    assert report.syntax.passed
    assert report.physics.passed


def test_validate_scenario_syntax_short_circuits():
    report = validate_scenario(SYNTAX_BROKEN)
    assert not report.passed
    # Physics/rules should be skipped
    assert not report.physics.passed
