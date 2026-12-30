"""A small NumPy-only gradient-boosted tree candidate for Phase 3.

Trees fit the logistic-loss residual (y - p) with shallow regression trees.
The candidate number of boosting rounds is selected on cutoff 4, then the
chosen model is refit on cutoffs 1-5 and scored once on cutoff 6.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from .phase3_model import FEATURES, apply_platt, binary_metrics, fit_platt, load_snapshots
except ImportError:
    from phase3_model import FEATURES, apply_platt, binary_metrics, fit_platt, load_snapshots

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
LEARNING_RATE = 0.05
MAX_DEPTH = 2
MIN_LEAF = 80
MAX_BINS = 16
ROUND_CANDIDATES = [40, 80, 120]


def _sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1 / (1 + np.exp(-z))


def _tree_fit(x: np.ndarray, residual: np.ndarray, max_depth: int = MAX_DEPTH,
              min_leaf: int = MIN_LEAF, max_bins: int = MAX_BINS):
    """Fit a squared-error regression tree to the current logistic residuals."""
    def grow(indices: np.ndarray, depth: int):
        y = residual[indices]
        leaf = float(y.mean())
        if depth >= max_depth or len(indices) < 2 * min_leaf:
            return ("leaf", leaf)
        best_gain, best_feature, best_threshold, best_order, best_pos = 0.0, None, None, None, None
        total_sse = float(np.sum((y - leaf) ** 2))
        positions = np.linspace(min_leaf, len(indices) - min_leaf,
                                min(max_bins, max(2, len(indices) // min_leaf)) + 1,
                                dtype=int)[1:-1]
        for feature in range(x.shape[1]):
            values = x[indices, feature]
            order = np.argsort(values, kind="mergesort")
            sorted_values = values[order]
            sorted_y = y[order]
            cumulative = np.cumsum(sorted_y)
            cumulative_sq = np.cumsum(sorted_y * sorted_y)
            for pos in np.unique(positions):
                if pos < min_leaf or len(indices) - pos < min_leaf:
                    continue
                if sorted_values[pos - 1] == sorted_values[pos]:
                    continue
                left_n, right_n = pos, len(indices) - pos
                left_sum, right_sum = cumulative[pos - 1], cumulative[-1] - cumulative[pos - 1]
                left_sq, right_sq = cumulative_sq[pos - 1], cumulative_sq[-1] - cumulative_sq[pos - 1]
                left_sse = left_sq - left_sum * left_sum / left_n
                right_sse = right_sq - right_sum * right_sum / right_n
                gain = total_sse - left_sse - right_sse
                if gain > best_gain:
                    best_gain = float(gain)
                    best_feature = feature
                    best_threshold = float((sorted_values[pos - 1] + sorted_values[pos]) / 2)
                    best_order = order
                    best_pos = int(pos)
        if best_feature is None:
            return ("leaf", leaf)
        sorted_indices = indices[best_order]
        left_idx, right_idx = sorted_indices[:best_pos], sorted_indices[best_pos:]
        return ("node", best_feature, best_threshold, grow(left_idx, depth + 1), grow(right_idx, depth + 1))

    return grow(np.arange(len(residual)), 0)


def _tree_predict(tree, x: np.ndarray) -> np.ndarray:
    if tree[0] == "leaf":
        return np.full(len(x), tree[1], dtype=float)
    _, feature, threshold, left, right = tree
    mask = x[:, feature] <= threshold
    out = np.empty(len(x), dtype=float)
    if mask.any():
        out[mask] = _tree_predict(left, x[mask])
    if (~mask).any():
        out[~mask] = _tree_predict(right, x[~mask])
    return out


def fit_boosting(x: np.ndarray, y: np.ndarray, n_estimators: int,
                 learning_rate: float = LEARNING_RATE) -> dict:
    x = np.log1p(np.maximum(np.asarray(x, dtype=float), 0))
    y = np.asarray(y, dtype=float)
    rate = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
    initial = float(np.log(rate / (1 - rate)))
    logits = np.full(len(y), initial, dtype=float)
    trees = []
    for _ in range(n_estimators):
        residual = y - _sigmoid(logits)
        tree = _tree_fit(x, residual)
        trees.append(tree)
        logits += learning_rate * _tree_predict(tree, x)
    return {"initial_logit": initial, "trees": trees, "learning_rate": float(learning_rate),
            "n_estimators": int(n_estimators)}


def predict_boosting(model: dict, x: np.ndarray) -> np.ndarray:
    x = np.log1p(np.maximum(np.asarray(x, dtype=float), 0))
    logits = np.full(len(x), model["initial_logit"], dtype=float)
    for tree in model["trees"]:
        logits += model["learning_rate"] * _tree_predict(tree, x)
    return _sigmoid(logits)


def main():
    REPORTS.mkdir(exist_ok=True)
    snaps = load_snapshots()
    features = FEATURES
    train_validation = pd.concat(snaps[:-3], ignore_index=True)
    validation = snaps[-3]
    validation_rows = []
    for rounds in ROUND_CANDIDATES:
        candidate = fit_boosting(train_validation[features].to_numpy(),
                                 train_validation["churn_next90"].to_numpy(), rounds)
        p = predict_boosting(candidate, validation[features].to_numpy())
        validation_rows.append({"rounds": rounds, **binary_metrics(validation["churn_next90"], p)})
    validation_metrics = pd.DataFrame(validation_rows).sort_values("brier")
    chosen_rounds = int(validation_metrics.iloc[0]["rounds"])

    train = pd.concat(snaps[:-2], ignore_index=True)
    calibration = snaps[-2]
    test = snaps[-1]
    model = fit_boosting(train[features].to_numpy(), train["churn_next90"].to_numpy(), chosen_rounds)
    p_boost_raw = predict_boosting(model, test[features].to_numpy())
    p_boost_calibration = predict_boosting(model, calibration[features].to_numpy())
    calibrator = fit_platt(p_boost_calibration, calibration["churn_next90"].to_numpy())
    p_boost = apply_platt(calibrator, p_boost_raw)
    p_logistic = pd.read_csv(ARTIFACTS / "phase3_test_predictions.csv")
    p_logistic = test.reset_index()[["Customer ID", "churn_next90"]].merge(
        p_logistic[["Customer ID", "p_churn_model"]], on="Customer ID", validate="one_to_one")
    metrics = pd.DataFrame([
        {"model": "Regularized logistic regression + Platt", **binary_metrics(
            p_logistic["churn_next90"].to_numpy(), p_logistic["p_churn_model"].to_numpy())},
        {"model": "Gradient boosting (uncalibrated)", **binary_metrics(test["churn_next90"], p_boost_raw)},
        {"model": "Gradient boosting + Platt", **binary_metrics(test["churn_next90"], p_boost)},
    ])
    predictions = test.reset_index()[["Customer ID", "cutoff_date", "churn_next90"]].copy()
    predictions["p_churn_gradient_boosting"] = p_boost
    predictions.to_csv(ARTIFACTS / "phase3_gradient_boosting_predictions.csv", index=False, float_format="%.6f")
    validation_metrics.to_csv(REPORTS / "phase3_gradient_boosting_validation.csv", index=False, float_format="%.6f")
    metrics.to_csv(REPORTS / "phase3_algorithm_comparison.csv", index=False, float_format="%.6f")
    summary = {
        "candidate": "gradient-boosted shallow regression trees on logistic residuals",
        "validation_cutoff": validation["cutoff_date"].iloc[0],
        "calibration_cutoff": calibration["cutoff_date"].iloc[0],
        "training_cutoffs": [s["cutoff_date"].iloc[0] for s in snaps[:-2]],
        "final_test_cutoff": test["cutoff_date"].iloc[0],
        "round_candidates": ROUND_CANDIDATES,
        "selected_rounds": chosen_rounds,
        "platt_calibrator": calibrator,
        "learning_rate": LEARNING_RATE,
        "max_depth": MAX_DEPTH,
        "minimum_leaf_rows": MIN_LEAF,
        "validation_metrics": validation_metrics.to_dict(orient="records"),
        "test_metrics": metrics.to_dict(orient="records"),
        "selection_rule": "choose number of trees by validation Brier score; fit before the separate calibration cutoff, calibrate there, and score once on the latest untouched cutoff",
    }
    (REPORTS / "phase3_gradient_boosting_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = [
        "# Gradient boosting comparison",
        "",
        "A NumPy-only gradient-boosted tree candidate was tested. Each shallow regression tree fits the current logistic residual; learning rate is 0.05, depth is 2, and leaves require at least 80 rows.",
        "",
        f"## Validation ({validation['cutoff_date'].iloc[0]}; trained only on earlier cutoffs)",
        validation_metrics.to_csv(index=False).strip(),
        "",
        f"Selected {chosen_rounds} trees using lowest validation Brier. The next cutoff ({calibration['cutoff_date'].iloc[0]}) fitted Platt calibration; the latest cutoff ({test['cutoff_date'].iloc[0]}) was kept as the final test.",
        "",
        "## Final out-of-time test comparison",
        metrics.to_csv(index=False).strip(),
        "",
        "Higher PR-AUC and ROC-AUC are better; lower Brier is better. Logistic regression remains the main model unless the validation-selected tree model is better on these held-out metrics.",
    ]
    (REPORTS / "phase3_algorithm_comparison.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(validation_metrics.to_string(index=False))
    print("\nFinal test comparison:\n", metrics.to_string(index=False))


if __name__ == "__main__":
    main()
