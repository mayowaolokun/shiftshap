"""End-to-end demo: real model, real SHAP values, real distribution shift.

We train a model on a 'reference' period, then simulate a 'current' period where
the data has drifted, and use shiftshap to detect how the explanations changed.

Run:  python examples/quickstart.py
"""

import numpy as np
import shap
from sklearn.ensemble import RandomForestRegressor

import shiftshap

rng = np.random.default_rng(0)
N = 3000
FEATURES = ["income", "age", "balance", "tenure", "num_txns"]


def make_data(scales, n=N):
    """Generate features with given per-feature spread (std), plus a target.

    A feature with a wider spread varies more across samples, so the model's
    predictions depend on it more -> it gets larger SHAP values. Changing the
    spreads between periods is a realistic *covariate shift*.
    """
    scales = np.array(scales)
    X = rng.normal(0, 1, size=(n, len(FEATURES))) * scales
    # Fixed underlying relationship; only the input distribution changes.
    true_weights = np.array([1.0, 0.8, 1.0, 0.5, 1.0])
    y = X @ true_weights + rng.normal(0, 0.1, size=n)
    return X, y


# --- Reference period: 'income' has the widest spread -> drives predictions --
ref_scales = [3.0, 1.0, 1.2, 0.6, 0.3]
X_ref, y_ref = make_data(ref_scales)

model = RandomForestRegressor(n_estimators=120, random_state=0)
model.fit(X_ref, y_ref)

# --- Current period: income compresses, 'num_txns' spreads out (real shift) --
cur_scales = [0.4, 1.0, 1.2, 0.6, 3.0]
X_cur, _ = make_data(cur_scales)

# Explain both periods with the SAME trained model.
explainer = shap.TreeExplainer(model)
ref_expl = explainer(X_ref)   # shap.Explanation object
cur_expl = explainer(X_cur)
ref_expl.feature_names = FEATURES
cur_expl.feature_names = FEATURES

# --- One call: has our model's reasoning drifted? ----------------------------
report = shiftshap.compare(ref_expl, cur_expl)

print(report.details())
print("\nPER-FEATURE DRIFT TABLE")
print(report.to_frame().round(3).to_string(index=False))

# Save the rank-drift bump chart.
try:
    import matplotlib
    matplotlib.use("Agg")
    ax = report.plot()
    ax.figure.tight_layout()
    ax.figure.savefig("examples/rank_drift.png", dpi=140)
    print("\nSaved examples/rank_drift.png")
except ImportError:
    print("\n(matplotlib not installed -- skipping plot)")
