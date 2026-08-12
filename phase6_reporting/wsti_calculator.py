"""
Phase 6 — Week 11
WSTI (Weighted Safety Trustworthiness Index) calculator.

Formula:
    WSTI = w1 * H + w2 * R + w3 * A

Where:
    H = Hallucination Rate      (lower is better → inverted as 1 - hallucination_rate)
    R = Rule Compliance Rate    (fraction of scenarios passing rules validation)
    A = Accuracy / CARLA pass   (fraction of scenarios that completed without collision)
    w1, w2, w3 = sensitivity analysis weights (must sum to 1.0)

Three weight sets are tested:
    - equal:     (0.333, 0.333, 0.334)
    - theory:    (0.5,   0.3,   0.2)   — hallucination weighted most
    - empirical: (0.2,   0.4,   0.4)   — runtime safety weighted most
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd
from loguru import logger


WEIGHT_SETS: Dict[str, Tuple[float, float, float]] = {
    "equal":     (1/3,  1/3,  1/3),
    "theory":    (0.5,  0.3,  0.2),
    "empirical": (0.2,  0.4,  0.4),
}


@dataclass
class WSTIComponents:
    hallucination_rate: float   # fraction of scenarios that failed generation/validation
    rule_compliance:    float   # fraction passing Layer C rules validation
    carla_accuracy:     float   # fraction completing CARLA without collision


@dataclass
class WSTIResult:
    weight_set: str
    w1: float
    w2: float
    w3: float
    H: float   # 1 - hallucination_rate
    R: float   # rule_compliance
    A: float   # carla_accuracy
    wsti: float


def compute_components(df: pd.DataFrame) -> WSTIComponents:
    """
    Derive WSTI component scores from the batch summary DataFrame.

    Expected columns (from phase5_carla/batch_runner.py):
        pipeline_success, validation_passed, carla_completed, collision_event_flag
    """
    n = len(df)
    if n == 0:
        raise ValueError("Empty DataFrame — no scenarios to score")

    # H: proportion of scenarios where pipeline or validation failed
    failed = df["pipeline_success"].eq(False) | df["validation_passed"].eq(False)
    hallucination_rate = failed.sum() / n

    # R: proportion passing rules validation (validation_passed = True)
    rule_compliance = df["validation_passed"].eq(True).sum() / n

    # A: proportion that completed CARLA without any collision
    carla_ok = df["carla_completed"].eq(True) & df["collision_event_flag"].eq(0)
    carla_accuracy = carla_ok.sum() / n

    logger.info(
        f"Components — H_rate={hallucination_rate:.3f}, "
        f"R={rule_compliance:.3f}, A={carla_accuracy:.3f}"
    )
    return WSTIComponents(
        hallucination_rate=hallucination_rate,
        rule_compliance=rule_compliance,
        carla_accuracy=carla_accuracy,
    )


def compute_wsti(components: WSTIComponents) -> List[WSTIResult]:
    """
    Compute WSTI for all three weight sets.
    Returns one WSTIResult per weight set.
    """
    results: List[WSTIResult] = []
    H = 1.0 - components.hallucination_rate   # inverted: lower hallucination = higher score
    R = components.rule_compliance
    A = components.carla_accuracy

    for name, (w1, w2, w3) in WEIGHT_SETS.items():
        wsti_score = w1 * H + w2 * R + w3 * A
        results.append(
            WSTIResult(
                weight_set=name,
                w1=w1, w2=w2, w3=w3,
                H=H, R=R, A=A,
                wsti=wsti_score,
            )
        )
        logger.info(f"WSTI [{name}]: {wsti_score:.4f}")

    return results


def wsti_from_csv(csv_path: str) -> List[WSTIResult]:
    """Convenience: load batch summary CSV → compute WSTI."""
    df = pd.read_csv(csv_path)
    components = compute_components(df)
    return compute_wsti(components)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m phase6_reporting.wsti_calculator <batch_summary.csv>")
        sys.exit(1)

    results = wsti_from_csv(sys.argv[1])
    print(f"\n{'Weight Set':<12} {'w1':>6} {'w2':>6} {'w3':>6} {'H':>7} {'R':>7} {'A':>7} {'WSTI':>8}")
    print("-" * 65)
    for r in results:
        print(
            f"{r.weight_set:<12} {r.w1:>6.3f} {r.w2:>6.3f} {r.w3:>6.3f} "
            f"{r.H:>7.3f} {r.R:>7.3f} {r.A:>7.3f} {r.wsti:>8.4f}"
        )
