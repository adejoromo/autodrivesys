"""Tests for Phase 6: WSTI calculator and statistical tests."""
import pytest
import pandas as pd
from phase6_reporting.wsti_calculator import compute_components, compute_wsti, WEIGHT_SETS
from phase6_reporting.statistical_tests import two_proportion_ztest, holm_bonferroni_correction


def _make_df(n=100, hall_rate=0.1, rule_fail_rate=0.05, cef_rate=0.1):
    """Create a synthetic batch summary DataFrame."""
    import numpy as np
    rng = np.random.default_rng(42)
    pipeline_success = rng.random(n) > hall_rate
    validation_passed = pipeline_success & (rng.random(n) > rule_fail_rate)
    carla_completed = validation_passed
    cef = (carla_completed) & (rng.random(n) < cef_rate)
    return pd.DataFrame({
        "pipeline_success":      pipeline_success,
        "validation_passed":     validation_passed,
        "carla_completed":       carla_completed,
        "collision_event_flag":  cef.astype(int),
    })


def test_compute_components_bounds():
    df = _make_df()
    comp = compute_components(df)
    assert 0.0 <= comp.hallucination_rate <= 1.0
    assert 0.0 <= comp.rule_compliance    <= 1.0
    assert 0.0 <= comp.carla_accuracy     <= 1.0


def test_wsti_all_weight_sets():
    df = _make_df()
    comp = compute_components(df)
    results = compute_wsti(comp)
    assert len(results) == len(WEIGHT_SETS)
    for r in results:
        assert 0.0 <= r.wsti <= 1.0


def test_wsti_weights_sum_to_one():
    for name, (w1, w2, w3) in WEIGHT_SETS.items():
        assert abs(w1 + w2 + w3 - 1.0) < 1e-9, f"{name} weights don't sum to 1"


def test_two_proportion_ztest_significant():
    # RAG: 10% hallucination, Baseline: 40% hallucination → should be significant
    result = two_proportion_ztest(10, 100, 40, 100, "Test")
    assert result.p_value < 0.05
    assert result.significant


def test_two_proportion_ztest_not_significant():
    # Near-identical rates → should NOT be significant
    result = two_proportion_ztest(10, 100, 11, 100, "Test")
    assert result.p_value > 0.05


def test_holm_bonferroni_correction():
    r1 = two_proportion_ztest(10, 100, 40, 100, "T1")
    r2 = two_proportion_ztest(10, 100, 11, 100, "T2")
    corrected = holm_bonferroni_correction([r1, r2])
    # T1 should remain significant, T2 should not
    sig_map = {r.test_name: r.significant for r in corrected}
    assert sig_map["T1"] is True
    assert sig_map["T2"] is False
