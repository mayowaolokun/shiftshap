"""Core drift metrics for SHAP explanations.

Dependency-light (NumPy only). Every function does one small, well-defined,
testable job. All metrics are documented in ``METRIC_DEFINITIONS`` so the
output is never a mystery number to the user.
"""

from __future__ import annotations

import warnings
import numpy as np


# ---------------------------------------------------------------------------
# Plain-language definitions of every metric shiftshap reports.
# Exposed to users via shiftshap.metric_definitions().
# ---------------------------------------------------------------------------
METRIC_DEFINITIONS = {
    "reference_importance": (
        "Global importance of the feature in the REFERENCE period: the mean "
        "absolute SHAP value across all reference samples. Higher = the feature "
        "influenced predictions more."
    ),
    "current_importance": (
        "Global importance of the feature in the CURRENT period (mean absolute "
        "SHAP value across all current samples)."
    ),
    "importance_change": (
        "current_importance minus reference_importance. Negative = the feature "
        "lost influence; positive = it gained influence."
    ),
    "psi": (
        "Population Stability Index of the feature's SHAP-value distribution "
        "between the two periods. 0 = no shift. Rule of thumb: <0.1 no "
        "significant shift, 0.1-0.2 moderate, >=0.2 significant."
    ),
    "reference_rank": "Importance rank in the reference period (1 = most important).",
    "current_rank": "Importance rank in the current period (1 = most important).",
    "rank_change": (
        "reference_rank minus current_rank. Positive = the feature climbed in "
        "importance; negative = it fell."
    ),
    "severity": (
        "Overall drift severity for the feature (low / medium / high), based on "
        "its PSI against the configured thresholds."
    ),
    "rank_correlation": (
        "Spearman correlation of the whole feature-importance ranking between "
        "periods. 1.0 = identical ordering, 0 = unrelated, -1.0 = reversed."
    ),
}


def to_shap_array(x, class_index: int | None = None) -> np.ndarray:
    """Normalise a SHAP input into a 2D array ``(n_samples, n_features)``.

    Accepts:
      * a ``shap.Explanation`` (uses its ``.values``),
      * a NumPy array / list / pandas DataFrame of SHAP values,
      * 1D (single feature), 2D, or 3D multi-class SHAP.

    Multi-class handling (3D input, shape ``(n_samples, n_features, n_classes)``):
      * ``class_index=None`` (default): aggregate across classes using the mean
        absolute value per (sample, feature) -> a non-negative contribution
        magnitude whose distribution can be tracked.
      * ``class_index=k``: analyse only class ``k``.
    """
    values = getattr(x, "values", x)  # duck-type shap.Explanation

    # pandas DataFrame / Series -> ndarray
    if hasattr(values, "to_numpy"):
        values = values.to_numpy()

    arr = np.asarray(values, dtype=float)

    if arr.size == 0:
        raise ValueError("SHAP input is empty (0 elements).")

    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim == 3:
        n_classes = arr.shape[2]
        if class_index is not None:
            if not 0 <= class_index < n_classes:
                raise ValueError(
                    f"class_index={class_index} out of range for "
                    f"{n_classes} classes."
                )
            arr = arr[:, :, class_index]
        else:
            # Aggregate across classes -> per (sample, feature) magnitude.
            arr = np.mean(np.abs(arr), axis=2)
    elif arr.ndim != 2:
        raise ValueError(
            f"Expected SHAP values with 1, 2 or 3 dimensions, got {arr.ndim}D "
            f"array of shape {arr.shape}."
        )

    if np.isinf(arr).any():
        raise ValueError(
            "SHAP input contains infinite values. Please clean these before "
            "comparing (inf usually signals an upstream bug)."
        )
    return arr


def drop_nan_pair(ref: np.ndarray, cur: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ref/cur 1D vectors with NaNs removed, plus the count dropped."""
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    return ref, cur, 0  # counts handled by caller for messaging


def mean_abs_importance(shap_arr: np.ndarray) -> np.ndarray:
    """Global feature importance = mean absolute SHAP value per feature.

    NaN-safe: NaN entries are ignored (nanmean). A feature that is entirely NaN
    returns 0.0 importance.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        imp = np.nanmean(np.abs(shap_arr), axis=0)
    return np.nan_to_num(imp, nan=0.0)


def importance_ranks(importance: np.ndarray) -> np.ndarray:
    """1-based ranks (1 = most important) for an importance vector."""
    order = np.argsort(-importance, kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def choose_bins(n_ref: int, requested_bins: int) -> int:
    """Pick a safe bin count so PSI stays meaningful for small samples.

    We want at least ~5 reference samples per bin. Never fewer than 2 bins.
    """
    safe = max(2, min(requested_bins, n_ref // 5)) if n_ref >= 10 else 2
    return safe


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Population Stability Index between two 1D distributions (NaN-safe).

    Bin edges come from quantiles of the reference. Returns 0.0 for a
    degenerate reference (no variation) or when there is too little data.
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]

    if len(reference) < 2 or len(current) < 1:
        return 0.0

    bins = choose_bins(len(reference), bins)

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(reference, quantiles)
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0  # near-constant reference -> no meaningful PSI
    edges[0], edges[-1] = -np.inf, np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_prop = np.clip(ref_counts / max(ref_counts.sum(), 1), epsilon, None)
    cur_prop = np.clip(cur_counts / max(cur_counts.sum(), 1), epsilon, None)

    return float(np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop)))


def spearman_rank_correlation(rank_a: np.ndarray, rank_b: np.ndarray) -> float:
    """Spearman correlation between two rank vectors (distinct ranks).

    1.0 = identical ordering, -1.0 = reversed. Returns 1.0 for <2 features.
    """
    rank_a = np.asarray(rank_a, dtype=float)
    rank_b = np.asarray(rank_b, dtype=float)
    n = len(rank_a)
    if n < 2:
        return 1.0
    d_squared = np.sum((rank_a - rank_b) ** 2)
    return float(1.0 - (6.0 * d_squared) / (n * (n**2 - 1)))


def severity_label(psi: float, thresholds: tuple[float, float] = (0.1, 0.2)) -> str:
    """Map a PSI value to low / medium / high using (medium, high) cut-offs."""
    low, high = thresholds
    if psi >= high:
        return "high"
    if psi >= low:
        return "medium"
    return "low"
