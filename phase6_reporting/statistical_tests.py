"""
Phase 6 — Week 12
Statistical significance tests.

Tests performed:
  1. Two-proportion z-test: API+RAG hallucination rate vs GPT-4 baseline
  2. Holm-Bonferroni correction for multiple comparisons
  3. Effect size (Cohen's h for proportions)

Null hypothesis H0: p_rag == p_baseline  (no difference in hallucination rates)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest


@dataclass
class ZTestResult:
    test_name: str
    n_treatment: int
    n_control: int
    p_treatment: float     # hallucination rate in treatment (RAG pipeline)
    p_control: float       # hallucination rate in control (baseline)
    z_statistic: float
    p_value: float
    significant: bool      # after Holm-Bonferroni correction
    cohens_h: float        # effect size


def two_proportion_ztest(
    successes_treatment: int,
    n_treatment: int,
    successes_control: int,
    n_control: int,
    test_name: str = "Hallucination Rate",
    alpha: float = 0.05,
) -> ZTestResult:
    """
    Two-proportion z-test comparing hallucination rates.

    Args:
        successes_treatment: number of HALLUCINATED scenarios in RAG pipeline
        n_treatment:         total scenarios in RAG pipeline
        successes_control:   number of HALLUCINATED scenarios in baseline
        n_control:           total scenarios in baseline
        alpha:               significance level (before correction)
    """
    count = np.array([successes_treatment, successes_control])
    nobs  = np.array([n_treatment, n_control])

    z_stat, p_val = proportions_ztest(count, nobs, alternative="two-sided")

    p_treat = successes_treatment / n_treatment
    p_ctrl  = successes_control  / n_control

    # Cohen's h effect size for proportions
    cohens_h = 2 * (np.arcsin(np.sqrt(p_treat)) - np.arcsin(np.sqrt(p_ctrl)))

    result = ZTestResult(
        test_name=test_name,
        n_treatment=n_treatment,
        n_control=n_control,
        p_treatment=p_treat,
        p_control=p_ctrl,
        z_statistic=float(z_stat),
        p_value=float(p_val),
        significant=p_val < alpha,   # corrected below if multiple tests
        cohens_h=float(cohens_h),
    )
    logger.info(
        f"[{test_name}] z={z_stat:.3f} p={p_val:.4f} "
        f"h={cohens_h:.3f} significant={result.significant}"
    )
    return result


def holm_bonferroni_correction(
    results: List[ZTestResult], alpha: float = 0.05
) -> List[ZTestResult]:
    """
    Apply Holm-Bonferroni correction to a list of test results.
    Updates the `significant` field in-place.
    """
    m = len(results)
    sorted_results = sorted(results, key=lambda r: r.p_value)

    for rank, result in enumerate(sorted_results):
        adjusted_alpha = alpha / (m - rank)
        result.significant = result.p_value < adjusted_alpha

    logger.info(f"Holm-Bonferroni correction applied across {m} tests")
    return results


def run_all_tests(
    rag_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    alpha: float = 0.05,
) -> List[ZTestResult]:
    """
    Run the full suite of statistical tests comparing RAG pipeline vs baseline.

    DataFrames must have columns: pipeline_success, validation_passed, collision_event_flag
    """
    test_results: List[ZTestResult] = []

    # -----------------------------------------------------------------------
    # Test 1: Hallucination Rate (generation + validation failure)
    # -----------------------------------------------------------------------
    rag_hall  = int((rag_df["pipeline_success"].eq(False) | rag_df["validation_passed"].eq(False)).sum())
    base_hall = int((baseline_df["pipeline_success"].eq(False) | baseline_df["validation_passed"].eq(False)).sum())

    test_results.append(
        two_proportion_ztest(
            successes_treatment=rag_hall,
            n_treatment=len(rag_df),
            successes_control=base_hall,
            n_control=len(baseline_df),
            test_name="Hallucination Rate",
            alpha=alpha,
        )
    )

    # -----------------------------------------------------------------------
    # Test 2: Rule Compliance Rate
    # -----------------------------------------------------------------------
    rag_rule_fail  = int(rag_df["validation_passed"].eq(False).sum())
    base_rule_fail = int(baseline_df["validation_passed"].eq(False).sum())

    test_results.append(
        two_proportion_ztest(
            successes_treatment=rag_rule_fail,
            n_treatment=len(rag_df),
            successes_control=base_rule_fail,
            n_control=len(baseline_df),
            test_name="Rule Violation Rate",
            alpha=alpha,
        )
    )

    # -----------------------------------------------------------------------
    # Test 3: CARLA Collision Rate
    # -----------------------------------------------------------------------
    rag_collision  = int(rag_df["collision_event_flag"].eq(1).sum())
    base_collision = int(baseline_df["collision_event_flag"].eq(1).sum())

    test_results.append(
        two_proportion_ztest(
            successes_treatment=rag_collision,
            n_treatment=len(rag_df),
            successes_control=base_collision,
            n_control=len(baseline_df),
            test_name="CARLA Collision Rate",
            alpha=alpha,
        )
    )

    # Apply multiple comparison correction
    test_results = holm_bonferroni_correction(test_results, alpha=alpha)
    return test_results


def print_results_table(results: List[ZTestResult]) -> None:
    print(f"\n{'Test':<25} {'n_rag':>6} {'n_base':>7} {'p_rag':>7} {'p_base':>8} "
          f"{'z':>7} {'p-val':>8} {'h':>7} {'sig':>5}")
    print("-" * 90)
    for r in results:
        print(
            f"{r.test_name:<25} {r.n_treatment:>6} {r.n_control:>7} "
            f"{r.p_treatment:>7.3f} {r.p_control:>8.3f} "
            f"{r.z_statistic:>7.3f} {r.p_value:>8.4f} "
            f"{r.cohens_h:>7.3f} {'YES' if r.significant else 'NO':>5}"
        )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python -m phase6_reporting.statistical_tests <rag_csv> <baseline_csv>")
        sys.exit(1)

    rag_df      = pd.read_csv(sys.argv[1])
    baseline_df = pd.read_csv(sys.argv[2])
    results     = run_all_tests(rag_df, baseline_df)
    print_results_table(results)
