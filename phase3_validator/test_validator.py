"""
Phase 3 — Validator Test Suite
Runs 10 scenarios per layer (30 total) and prints a full report.

Usage:
  cd /home/l2e/New_Project/autodrivesys
  source .venv/bin/activate
  python -m phase3_validator.test_validator
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

from dataclasses import dataclass
from typing import List, Tuple

from phase3_validator.syntax_validator  import validate_syntax
from phase3_validator.physics_validator import validate_physics
from phase3_validator.rules_validator   import validate_rules
from phase3_validator.validator         import validate_scenario

# ---------------------------------------------------------------------------
# Shared Scenic code blocks
# ---------------------------------------------------------------------------

_VALID_BASE = """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model
"""

# ---------------------------------------------------------------------------
# Layer A — Syntax tests (5 PASS, 5 FAIL)
# ---------------------------------------------------------------------------

SYNTAX_TESTS: List[Tuple[str, str, bool]] = [
    (
        "Red-light stop behavior",
        _VALID_BASE + """\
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
        "Pedestrian yield",
        _VALID_BASE + """\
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
        "Fog driving scenario",
        _VALID_BASE + """\
behavior FogDrive():
    while True:
        take FollowLaneAction(speed=5.0)
ego = Car with behavior FogDrive()
lead = Car ahead of ego by Range(20, 40), with behavior FollowLaneAction(speed=5.0)
""",
        True,
    ),
    (
        "Emergency vehicle pull-over",
        _VALID_BASE + """\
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
        "School zone reduced speed",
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
        "Bad indentation in behavior",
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
        "def used instead of behavior",
        _VALID_BASE + """\
def Drive():
    while True:
        take FollowLaneAction(speed=8.0)
ego = Car with behavior Drive()
""",
        False,
    ),
    (
        "take used as variable name",
        _VALID_BASE + """\
behavior Bad():
    take = 5
ego = Car with behavior Bad()
""",
        False,
    ),
]

# ---------------------------------------------------------------------------
# Layer B — Physics tests (5 PASS, 5 FAIL)
# ---------------------------------------------------------------------------

PHYSICS_TESTS: List[Tuple[str, str, bool]] = [
    (
        "Speed within bounds (8.0 m/s)",
        _VALID_BASE + """\
behavior Drive():
    while True:
        take FollowLaneAction(speed=8.0)
ego = Car with behavior Drive()
""",
        True,
    ),
    (
        "Speed at limit (55.0 m/s)",
        _VALID_BASE + """\
behavior Highway():
    while True:
        take FollowLaneAction(speed=55.0)
ego = Car with behavior Highway()
""",
        True,
    ),
    (
        "Brake value within bounds (0.8)",
        _VALID_BASE + """\
behavior Brake():
    take SetBrakeAction(0.8)
ego = Car with behavior Brake()
""",
        True,
    ),
    (
        "Valid fog density (60)",
        _VALID_BASE + """\
behavior FogDrive():
    take SetWeatherAction(fog_density=60, wetness=40)
    while True:
        take FollowLaneAction(speed=5.0)
ego = Car with behavior FogDrive()
""",
        True,
    ),
    (
        "Valid Range values",
        _VALID_BASE + """\
behavior Follow():
    while True:
        take FollowLaneAction(speed=10.0)
ego = Car with behavior Follow()
lead = Car ahead of ego by Range(10, 50), with behavior FollowLaneAction(speed=10.0)
""",
        True,
    ),
    (
        "Speed violation (500 m/s)",
        _VALID_BASE + """\
behavior TooFast():
    while True:
        take FollowLaneAction(speed=500.0)
ego = Car with behavior TooFast()
""",
        False,
    ),
    (
        "Brake value out of range (1.5)",
        _VALID_BASE + """\
behavior HardBrake():
    take SetBrakeAction(1.5)
ego = Car with behavior HardBrake()
""",
        False,
    ),
    (
        "Negative speed (-10 m/s)",
        _VALID_BASE + """\
behavior Reverse():
    speed = -10.0
    while True:
        take FollowLaneAction(speed=-10.0)
ego = Car with behavior Reverse()
""",
        False,
    ),
    (
        "Fog density over 100 (150)",
        _VALID_BASE + """\
behavior SuperFog():
    take SetWeatherAction(fog_density=150, wetness=200)
    while True:
        take FollowLaneAction(speed=5.0)
ego = Car with behavior SuperFog()
""",
        False,
    ),
    (
        "Range min >= max (Range(50, 10))",
        _VALID_BASE + """\
behavior BadRange():
    while True:
        take FollowLaneAction(speed=10.0)
ego = Car with behavior BadRange()
lead = Car ahead of ego by Range(50, 10), with behavior FollowLaneAction(speed=10.0)
""",
        False,
    ),
]

# ---------------------------------------------------------------------------
# Layer C — Rules tests (5 PASS, 5 FAIL)
# ---------------------------------------------------------------------------

RULES_TESTS: List[Tuple[str, str, bool]] = [
    (
        "Ego stops at red light (compliant)",
        _VALID_BASE + """\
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
        "Adversary runs red light (ego compliant)",
        _VALID_BASE + """\
behavior FollowLaw():
    while True:
        take FollowLaneAction(speed=8.0)
behavior RunRedLight():
    take FollowLaneAction(speed=15.0)
ego = Car with behavior FollowLaw()
adversary = Car at intersection, with behavior RunRedLight()
""",
        True,
    ),
    (
        "Valid stop sign behavior",
        """\
param map = localPath('../maps/Town05.xodr')
param carla_map = 'Town05'
model scenic.simulators.carla.model
behavior StopAtSign():
    take SetBrakeAction(1.0)
    take FollowLaneAction(speed=6.0)
ego = Car with behavior StopAtSign()
sign = StopSign ahead of ego
""",
        True,
    ),
    (
        "School zone with correct speed",
        _VALID_BASE + """\
behavior SchoolZone():
    while True:
        take FollowLaneAction(speed=4.0)
ego = Car with behavior SchoolZone()
child1 = Pedestrian on sidewalk
""",
        True,
    ),
    (
        "Pedestrian crossing with yield",
        _VALID_BASE + """\
behavior YieldToPed():
    while True:
        if withinDistanceToAnyObjs(self, 15):
            take SetBrakeAction(0.8)
        else:
            take FollowLaneAction(speed=6.0)
ego = Car with behavior YieldToPed()
ped = Pedestrian on crosswalk
""",
        True,
    ),
    (
        "Missing ego definition",
        _VALID_BASE + """\
car = Car with behavior FollowLaneAction(speed=10.0)
other = Car with behavior FollowLaneAction(speed=10.0)
""",
        False,
    ),
    (
        "Missing map param",
        """\
model scenic.simulators.carla.model
behavior Drive():
    while True:
        take FollowLaneAction(speed=8.0)
ego = Car with behavior Drive()
""",
        False,
    ),
    (
        "Wrong way driving without adversary context",
        _VALID_BASE + """\
behavior WrongWay():
    take FollowLaneAction(speed=oncoming)
ego = Car with behavior WrongWay()
""",
        False,
    ),
    (
        "Missing carla_map param",
        """\
param map = localPath('../maps/Town03.xodr')
model scenic.simulators.carla.model
behavior Drive():
    while True:
        take FollowLaneAction(speed=8.0)
ego = Car with behavior Drive()
""",
        False,
    ),
    (
        "Ego runs red light without brake",
        _VALID_BASE + """\
behavior RunRed():
    while True:
        if ego.trafficLightState == TrafficLightColor.RED:
            take FollowLaneAction(speed=15.0)
ego = Car with behavior RunRed()
""",
        False,
    ),
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    name:     str
    expected: bool
    got:      bool
    errors:   List[str]

    @property
    def correct(self) -> bool:
        return self.expected == self.got

    @property
    def label(self) -> str:
        return "✓ CORRECT" if self.correct else "✗ WRONG"


def run_layer(
    layer_name: str,
    tests: List[Tuple[str, str, bool]],
    validate_fn,
) -> List[TestResult]:
    results: List[TestResult] = []
    print(f"\n{'=' * 68}")
    print(f"  Layer {layer_name} — {len(tests)} Test Scenarios")
    print(f"{'=' * 68}")

    for i, (name, code, expected) in enumerate(tests, 1):
        result = validate_fn(code)
        tr = TestResult(
            name=name,
            expected=expected,
            got=result.passed,
            errors=result.errors,
        )
        results.append(tr)

        exp_str = "PASS" if expected else "FAIL"
        got_str = "PASS" if result.passed else "FAIL"

        print(f"\n  [{i:02d}] {name}")
        print(f"       Expected: {exp_str:<4} | Got: {got_str:<4} | {tr.label}")
        if result.errors:
            for e in result.errors:
                print(f"       ↳ {e[:100]}")

    correct = sum(1 for r in results if r.correct)
    print(f"\n  Score: {correct}/{len(tests)} correct")
    return results


def main() -> None:
    print("\n" + "=" * 68)
    print("  Phase 3 — Complete Validator Test Suite (30 scenarios)")
    print("=" * 68)

    all_results: List[TestResult] = []

    all_results.extend(run_layer("A (Syntax)",  SYNTAX_TESTS,  validate_syntax))
    all_results.extend(run_layer("B (Physics)", PHYSICS_TESTS, validate_physics))
    all_results.extend(run_layer("C (Rules)",   RULES_TESTS,   validate_rules))

    # Full pipeline test using validate_scenario()
    print(f"\n{'=' * 68}")
    print("  Full Pipeline Tests (validate_scenario)")
    print(f"{'=' * 68}")

    pipeline_tests = [
        ("Valid complete scenario",   SYNTAX_TESTS[0][1],   True),
        ("Physics violation",         PHYSICS_TESTS[5][1],  False),
        ("Missing ego",               RULES_TESTS[5][1],    False),
        ("Missing map",               RULES_TESTS[6][1],    False),
    ]

    pipeline_results: List[TestResult] = []
    for i, (name, code, expected) in enumerate(pipeline_tests, 1):
        report = validate_scenario(code)
        tr = TestResult(
            name=name,
            expected=expected,
            got=report.passed,
            errors=report.all_errors,
        )
        pipeline_results.append(tr)
        exp_str = "PASS" if expected else "FAIL"
        got_str = "PASS" if report.passed else "FAIL"
        print(f"\n  [{i:02d}] {name}")
        print(f"       Expected: {exp_str:<4} | Got: {got_str:<4} | {tr.label}")
        print(f"       {report.summary()}")
        if report.all_errors:
            for e in report.all_errors:
                print(f"       ↳ {e[:100]}")

    # Final summary
    total_correct = sum(1 for r in all_results if r.correct)
    pipeline_correct = sum(1 for r in pipeline_results if r.correct)
    grand_total = len(all_results) + len(pipeline_results)
    grand_correct = total_correct + pipeline_correct

    print(f"\n{'=' * 68}")
    print(f"  FINAL RESULTS")
    print(f"{'=' * 68}")
    print(f"  Layer A (Syntax)  : {sum(1 for r in all_results[:10]  if r.correct)}/10")
    print(f"  Layer B (Physics) : {sum(1 for r in all_results[10:20] if r.correct)}/10")
    print(f"  Layer C (Rules)   : {sum(1 for r in all_results[20:]   if r.correct)}/10")
    print(f"  Full Pipeline     : {pipeline_correct}/{len(pipeline_results)}")
    print(f"  {'─' * 40}")
    print(f"  Grand Total       : {grand_correct}/{grand_total}")
    print("=" * 68)


if __name__ == "__main__":
    main()
