"""Tests for shiftshap. Run with: pytest"""

import numpy as np
import pytest

import shiftshap
from shiftshap.metrics import (
    importance_ranks,
    mean_abs_importance,
    population_stability_index,
    severity_label,
    spearman_rank_correlation,
)


def test_psi_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert population_stability_index(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_positive_for_shifted_distribution():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, size=5000)
    cur = rng.normal(3, 1, size=5000)  # clearly shifted
    assert population_stability_index(ref, cur) > 0.2


def test_importance_and_ranks():
    # feature 1 has the largest magnitude -> rank 1
    arr = np.array([[0.1, -2.0, 0.5], [0.2, 2.0, -0.5]])
    imp = mean_abs_importance(arr)
    assert np.argmax(imp) == 1
    ranks = importance_ranks(imp)
    assert ranks[1] == 1


def test_spearman_bounds():
    a = np.array([1, 2, 3, 4])
    assert spearman_rank_correlation(a, a) == pytest.approx(1.0)
    assert spearman_rank_correlation(a, a[::-1]) == pytest.approx(-1.0)


def test_severity_thresholds():
    assert severity_label(0.05) == "low"
    assert severity_label(0.15) == "medium"
    assert severity_label(0.30) == "high"


def test_compare_end_to_end_detects_drift():
    rng = np.random.default_rng(42)
    n = 2000
    # Reference: feature 0 dominates. Current: feature 2 takes over.
    ref = np.column_stack([
        rng.normal(0, 2.0, n),   # big
        rng.normal(0, 0.5, n),
        rng.normal(0, 0.2, n),   # small
    ])
    cur = np.column_stack([
        rng.normal(0, 0.2, n),   # now small
        rng.normal(0, 0.5, n),
        rng.normal(0, 2.0, n),   # now big
    ])
    report = shiftshap.compare(ref, cur, feature_names=["a", "b", "c"])
    frame = report.to_frame()

    # The top driver should have flipped from 'a' to 'c'.
    top_ref = frame.sort_values("reference_rank").iloc[0]["feature"]
    top_cur = frame.sort_values("current_rank").iloc[0]["feature"]
    assert top_ref == "a"
    assert top_cur == "c"
    # Rank ordering reversed -> strongly negative Spearman.
    assert report.rank_correlation < 0
    assert report.n_high >= 1


def test_feature_count_mismatch_raises():
    with pytest.raises(ValueError):
        shiftshap.compare(np.zeros((10, 3)), np.zeros((10, 4)))


def test_accepts_explanation_like_object():
    class FakeExplanation:
        def __init__(self, values, feature_names):
            self.values = values
            self.feature_names = feature_names

    rng = np.random.default_rng(7)
    ref = FakeExplanation(rng.normal(size=(100, 2)), ["x", "y"])
    cur = FakeExplanation(rng.normal(size=(100, 2)), ["x", "y"])
    report = shiftshap.compare(ref, cur)
    assert list(report.to_frame()["feature"]) == ["x", "y"] or set(
        report.to_frame()["feature"]
    ) == {"x", "y"}


# ---------------------------------------------------------------------------
# v0.2 hardening tests: multi-class, messy inputs, clear errors, clarity
# ---------------------------------------------------------------------------

def test_multiclass_3d_aggregates():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(200, 4, 3))
    cur = rng.normal(size=(200, 4, 3))
    report = shiftshap.compare(ref, cur)
    assert report.n_features == 4  # collapsed across classes


def test_multiclass_class_index_selects_one_class():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(200, 4, 3))
    cur = rng.normal(size=(200, 4, 3))
    report = shiftshap.compare(ref, cur, class_index=1)
    assert report.n_features == 4


def test_bad_class_index_raises():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        shiftshap.compare(rng.normal(size=(50, 4, 3)), rng.normal(size=(50, 4, 3)), class_index=9)


def test_inf_input_raises_clearly():
    x = np.zeros((10, 3)); x[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        shiftshap.compare(x, np.zeros((10, 3)))


def test_empty_input_raises():
    with pytest.raises(ValueError, match="empty"):
        shiftshap.compare(np.array([]), np.array([]))


def test_nan_is_handled_with_note():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(200, 3)); ref[::10, 1] = np.nan
    with pytest.warns(UserWarning):
        report = shiftshap.compare(ref, rng.normal(size=(200, 3)))
    assert any("NaN" in n for n in report.notes)


def test_small_sample_warns():
    rng = np.random.default_rng(0)
    with pytest.warns(UserWarning, match="unreliable"):
        report = shiftshap.compare(rng.normal(size=(5, 3)), rng.normal(size=(5, 3)))
    assert any("unreliable" in n for n in report.notes)


def test_dataframe_input_accepted():
    import pandas as pd
    rng = np.random.default_rng(0)
    ref = pd.DataFrame(rng.normal(size=(100, 3)), columns=["a", "b", "c"])
    cur = pd.DataFrame(rng.normal(size=(100, 3)), columns=["a", "b", "c"])
    report = shiftshap.compare(ref, cur)
    assert report.n_features == 3


def test_bad_thresholds_raise():
    with pytest.raises(ValueError):
        shiftshap.compare(np.zeros((50, 2)), np.zeros((50, 2)), psi_thresholds=(0.3, 0.1))


def test_details_and_definitions_are_strings():
    rng = np.random.default_rng(0)
    report = shiftshap.compare(rng.normal(size=(100, 3)), rng.normal(size=(100, 3)))
    assert isinstance(report.details(), str)
    defs = shiftshap.metric_definitions()
    assert "psi" in defs and isinstance(defs["psi"], str)
