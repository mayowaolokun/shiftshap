"""The main entry point: ``shiftshap.compare``.

Give it SHAP explanations from two points in time (or two data batches) and it
tells you which features' importance has drifted, by how much, how severely,
and whether your most important features have reordered.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .metrics import (
    METRIC_DEFINITIONS,
    choose_bins,
    importance_ranks,
    mean_abs_importance,
    population_stability_index,
    severity_label,
    spearman_rank_correlation,
    to_shap_array,
)


def metric_definitions() -> dict:
    """Return plain-language definitions of every metric shiftshap reports."""
    return dict(METRIC_DEFINITIONS)


def _resolve_feature_names(feature_names, reference_shap, current_shap, n_features):
    if feature_names is not None:
        names = list(feature_names)
    else:
        names = (
            getattr(reference_shap, "feature_names", None)
            or getattr(current_shap, "feature_names", None)
        )
    if names is None:
        names = [f"feature_{i}" for i in range(n_features)]
    names = [str(n) for n in names]
    if len(names) != n_features:
        raise ValueError(
            f"Got {len(names)} feature names but SHAP values have "
            f"{n_features} features."
        )
    return names


class DriftReport:
    """Result of a ``compare`` call. Print it, tabulate it, or plot it."""

    def __init__(self, frame: pd.DataFrame, rank_correlation: float,
                 psi_thresholds: tuple[float, float], notes: Optional[list] = None):
        self._frame = frame.sort_values("psi", ascending=False).reset_index(drop=True)
        self.rank_correlation = rank_correlation
        self.psi_thresholds = psi_thresholds
        self.notes = notes or []

    def to_frame(self) -> pd.DataFrame:
        """Full per-feature drift table, sorted biggest-mover first."""
        return self._frame.copy()

    @property
    def n_features(self) -> int:
        return len(self._frame)

    @property
    def n_high(self) -> int:
        return int((self._frame["severity"] == "high").sum())

    @property
    def n_medium(self) -> int:
        return int((self._frame["severity"] == "medium").sum())

    def summary(self) -> str:
        """A short, human-readable one-to-three line summary."""
        total = self.n_features
        lines = [
            f"{self.n_high} of {total} feature(s) show HIGH explanation drift "
            f"({self.n_medium} medium)."
        ]
        ref_top = self._frame.sort_values("reference_rank").iloc[0]
        cur_top = self._frame.sort_values("current_rank").iloc[0]
        if ref_top["feature"] != cur_top["feature"]:
            lines.append(
                f"Top driver changed from '{ref_top['feature']}' to "
                f"'{cur_top['feature']}'."
            )
        else:
            lines.append(f"Top driver unchanged ('{cur_top['feature']}').")
        lines.append(f"Overall rank stability (Spearman): {self.rank_correlation:.2f}.")
        return " ".join(lines)

    def details(self, top_n: int = 5) -> str:
        """A plain-English narrative of the biggest movers -- explicit for users."""
        low, high = self.psi_thresholds
        out = [self.summary(), ""]
        out.append(f"PSI thresholds: medium >= {low}, high >= {high}.")
        out.append(f"Top {min(top_n, self.n_features)} features by drift:")
        for _, r in self._frame.head(top_n).iterrows():
            direction = "gained" if r["importance_change"] > 0 else "lost"
            move = ""
            if r["rank_change"] > 0:
                move = f", climbed {int(r['rank_change'])} rank(s)"
            elif r["rank_change"] < 0:
                move = f", fell {int(-r['rank_change'])} rank(s)"
            out.append(
                f"  - {r['feature']}: PSI={r['psi']:.3f} ({r['severity']}); "
                f"{direction} influence "
                f"({r['reference_importance']:.3f} -> {r['current_importance']:.3f}){move}."
            )
        if self.notes:
            out.append("")
            out.append("Notes:")
            out.extend(f"  - {n}" for n in self.notes)
        return "\n".join(out)

    def __repr__(self) -> str:
        return f"<DriftReport: {self.summary()}>"

    def plot(self, ax=None, top_n: Optional[int] = None):
        """Bump chart of feature-importance rank: reference vs current.

        Needs matplotlib (optional). Returns the Axes.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Plotting needs matplotlib. Install with: pip install shiftshap[plot]"
            ) from exc

        frame = self._frame.copy()
        if top_n is not None:
            keep = frame.nsmallest(top_n, "reference_rank")["feature"]
            frame = frame[frame["feature"].isin(keep)]

        if ax is None:
            _, ax = plt.subplots(figsize=(6, max(3, 0.4 * len(frame) + 1)))

        colours = {"high": "#d1495b", "medium": "#edae49", "low": "#9aa5b1"}
        for _, row in frame.iterrows():
            ax.plot(
                [0, 1], [row["reference_rank"], row["current_rank"]],
                marker="o", linewidth=2.2,
                color=colours.get(row["severity"], "#9aa5b1"),
            )
            ax.annotate(f" {row['feature']}", (1, row["current_rank"]),
                        va="center", fontsize=9, color="#2b2b2b")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["reference", "current"])
        ax.set_ylabel("importance rank (1 = most important)")
        ax.invert_yaxis()
        ax.set_xlim(-0.15, 1.55)
        ax.set_title("SHAP importance rank drift")
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        return ax


def compare(
    reference_shap,
    current_shap,
    feature_names: Optional[Sequence[str]] = None,
    bins: int = 10,
    psi_thresholds: tuple[float, float] = (0.1, 0.2),
    class_index: Optional[int] = None,
) -> DriftReport:
    """Compare two sets of SHAP explanations and report drift.

    Parameters
    ----------
    reference_shap, current_shap
        SHAP values for the two periods: a ``shap.Explanation``, NumPy array,
        list, or DataFrame of shape ``(n_samples, n_features)``. 3D multi-class
        SHAP is supported (see ``class_index``). Sample counts may differ; the
        feature count must match.
    feature_names
        Optional; else taken from a ``shap.Explanation`` or defaulted.
    bins
        Requested number of quantile bins for PSI (auto-reduced for small data).
    psi_thresholds
        ``(medium, high)`` PSI cut-offs for severity.
    class_index
        For multi-class SHAP: pick a single class. Default aggregates classes.

    Returns
    -------
    DriftReport
    """
    if not (isinstance(psi_thresholds, (tuple, list)) and len(psi_thresholds) == 2
            and psi_thresholds[0] <= psi_thresholds[1]):
        raise ValueError("psi_thresholds must be (medium, high) with medium <= high.")

    ref = to_shap_array(reference_shap, class_index=class_index)
    cur = to_shap_array(current_shap, class_index=class_index)

    if ref.shape[1] != cur.shape[1]:
        raise ValueError(
            f"Feature count mismatch: reference has {ref.shape[1]} features, "
            f"current has {cur.shape[1]}."
        )

    n_features = ref.shape[1]
    names = _resolve_feature_names(feature_names, reference_shap, current_shap, n_features)

    notes = []
    if np.isnan(ref).any() or np.isnan(cur).any():
        n_bad = int(np.isnan(ref).any(axis=1).sum() + np.isnan(cur).any(axis=1).sum())
        notes.append(
            f"{n_bad} sample(s) contained NaN SHAP values and were ignored "
            f"per-feature where needed."
        )
        warnings.warn(notes[-1], stacklevel=2)

    eff_bins = choose_bins(ref.shape[0], bins)
    if eff_bins < bins:
        notes.append(
            f"Reference has {ref.shape[0]} samples; PSI bins reduced from "
            f"{bins} to {eff_bins} to stay meaningful."
        )

    min_n = min(ref.shape[0], cur.shape[0])
    if min_n < 30:
        msg = (
            f"Only {min_n} sample(s) in the smaller period. PSI/drift results "
            f"are unreliable below ~30 samples and may show false alarms -- "
            f"treat severities with caution."
        )
        notes.append(msg)
        warnings.warn(msg, stacklevel=2)

    ref_imp = mean_abs_importance(ref)
    cur_imp = mean_abs_importance(cur)
    ref_rank = importance_ranks(ref_imp)
    cur_rank = importance_ranks(cur_imp)

    psi = np.array([
        population_stability_index(ref[:, j], cur[:, j], bins=bins)
        for j in range(n_features)
    ])
    severity = [severity_label(p, psi_thresholds) for p in psi]

    frame = pd.DataFrame({
        "feature": names,
        "reference_importance": ref_imp,
        "current_importance": cur_imp,
        "importance_change": cur_imp - ref_imp,
        "psi": psi,
        "reference_rank": ref_rank,
        "current_rank": cur_rank,
        "rank_change": ref_rank - cur_rank,
        "severity": severity,
    })

    rank_corr = spearman_rank_correlation(ref_rank, cur_rank)
    return DriftReport(frame, rank_correlation=rank_corr,
                       psi_thresholds=tuple(psi_thresholds), notes=notes)
