"""shiftshap -- monitor whether your model's SHAP explanations still hold as data drifts.

Quickstart
----------
>>> import shiftshap
>>> report = shiftshap.compare(reference_shap_values, current_shap_values)
>>> print(report.summary())      # one-line verdict
>>> print(report.details())      # plain-English narrative of the biggest movers
>>> report.to_frame()            # full per-feature table
>>> report.plot()                # rank-drift bump chart (needs matplotlib)
>>> shiftshap.metric_definitions()  # what every column means
"""

from .core import DriftReport, compare, metric_definitions
from .metrics import (
    METRIC_DEFINITIONS,
    mean_abs_importance,
    population_stability_index,
    spearman_rank_correlation,
)

__all__ = [
    "compare",
    "DriftReport",
    "metric_definitions",
    "METRIC_DEFINITIONS",
    "population_stability_index",
    "mean_abs_importance",
    "spearman_rank_correlation",
]

__version__ = "0.2.0"
