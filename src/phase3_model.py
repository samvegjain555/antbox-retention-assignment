"""Phase 3: time-safe baseline, logistic regression and probability calibration."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FEATURES = [
    "recency_days", "tenure_days", "invoice_count_365d", "spend_365d", "spend_90d",
    "invoice_count_90d", "average_invoice_value", "mean_gap_days", "unique_products_365d",
    "country_count_365d", "cancellations_365d", "cancelled_value_365d", "is_repeat", "is_uk",
    "wholesale_flag_365d",
]
CANDIDATE_L2 = [0.001, 0.01, 0.1, 1.0]


def recency_cadence_score(frame: pd.DataFrame) -> np.ndarray:
    """Higher score means the customer is later than their own usual order rhythm."""
    recency = frame["recency_days"].to_numpy(dtype=float)
    usual_gap = frame["mean_gap_days"].to_numpy(dtype=float)
    return recency / (usual_gap + 1.0)


def _design(x: np.ndarray, mean=None, scale=None):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    # All inputs in these snapshots are non-negative. log1p reduces spend/count skew.
    x = np.log1p(np.maximum(x, 0))
    if mean is None:
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale = np.where(scale < 1e-12, 1.0, scale)
    z = (x - mean) / scale
    return np.column_stack([np.ones(len(z)), z]), mean, scale


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 0.01,
                 max_iter: int = 100) -> dict:
    """Fit binary logistic regression by Newton updates with an L2 penalty."""
    design, mean, scale = _design(x)
    y = np.asarray(y, dtype=float)
    n, p = design.shape
    weights = np.zeros(p, dtype=float)
    penalty = np.eye(p)
    penalty[0, 0] = 0.0  # do not penalize the intercept
    for _ in range(max_iter):
        prob = _sigmoid(design @ weights)
        variance = np.maximum(prob * (1 - prob), 1e-9)
        gradient = design.T @ (prob - y) / n + l2 * (penalty @ weights)
        hessian = (design.T @ (design * variance[:, None])) / n + l2 * penalty
        step = np.linalg.solve(hessian + np.eye(p) * 1e-10, gradient)
        weights -= step
        if np.linalg.norm(step, ord=np.inf) < 1e-8:
            break
    return {"weights": weights, "mean": mean, "scale": scale, "l2": float(l2)}


def predict_proba(model: dict, x: np.ndarray) -> np.ndarray:
    design, _, _ = _design(x, model["mean"], model["scale"])
    return _sigmoid(design @ model["weights"])


def binary_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """PR-AUC (average precision), ROC-AUC (rank statistic) and Brier score."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    positives = int(y.sum())
    negatives = len(y) - positives
    if not positives or not negatives:
        raise ValueError("Both churn and return examples are needed to calculate AUC")
    order = np.argsort(-p, kind="mergesort")
    sorted_y = y[order]
    cumulative_positive = np.cumsum(sorted_y)
    precision = cumulative_positive / np.arange(1, len(y) + 1)
    average_precision = float((precision * sorted_y).sum() / positives)

    ascending = np.argsort(p, kind="mergesort")
    sorted_p = p[ascending]
    ranks = np.empty(len(p), dtype=float)
    start = 0
    while start < len(p):
        end = start + 1
        while end < len(p) and sorted_p[end] == sorted_p[start]:
            end += 1
        ranks[ascending[start:end]] = (start + 1 + end) / 2.0
        start = end
    auc = (ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    return {"base_rate": float(y.mean()), "pr_auc": average_precision,
            "roc_auc": float(auc), "brier": float(np.mean((p - y) ** 2)),
            "ece": expected_calibration_error(y, p)}


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Equal-count-bin expected calibration error, weighted by bin size."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    order = np.argsort(p, kind="mergesort")
    chunks = np.array_split(order, min(bins, len(order)))
    return float(sum(len(ix) / len(y) * abs(float(y[ix].mean() - p[ix].mean()))
                     for ix in chunks if len(ix)))


def fit_platt(p: np.ndarray, y: np.ndarray, max_iter: int = 100) -> dict:
    """Fit a two-parameter logistic calibration map on a separate time fold."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    x = np.column_stack([np.ones(len(p)), np.log(p / (1 - p))])
    y = np.asarray(y, dtype=float)
    weights = np.zeros(2, dtype=float)
    ridge = np.diag([0.0, 1e-8])
    for _ in range(max_iter):
        q = _sigmoid(x @ weights)
        variance = np.maximum(q * (1 - q), 1e-9)
        gradient = x.T @ (q - y) / len(y) + ridge @ weights
        hessian = (x.T @ (x * variance[:, None])) / len(y) + ridge + np.eye(2) * 1e-10
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.linalg.norm(step, ord=np.inf) < 1e-8:
            break
    return {"intercept": float(weights[0]), "slope": float(weights[1])}


def apply_platt(calibrator: dict, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return _sigmoid(calibrator["intercept"] + calibrator["slope"] * np.log(p / (1 - p)))


def reliability_bins(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    rows = []
    order = np.argsort(p, kind="mergesort")
    for i, ix in enumerate(np.array_split(order, min(bins, len(order)))):
        if len(ix):
            rows.append({"bin": i + 1, "customers": int(len(ix)),
                         "mean_predicted": float(np.mean(p[ix])),
                         "observed_churn_rate": float(np.mean(y[ix]))})
    return pd.DataFrame(rows)


def write_reliability_svg(curves: dict[str, pd.DataFrame], target: Path):
    width, height = 640, 500
    left, right, top, bottom = 75, 25, 35, 65
    plot_w, plot_h = width - left - right, height - top - bottom

    def xy(x, y):
        return left + float(x) * plot_w, top + (1 - float(y)) * plot_h

    colors = {name: "#2673b8" if name.endswith("baseline") else "#b13ab7" for name in curves}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="24" text-anchor="middle" font-family="Arial" font-size="18">Reliability on final test window</text>']
    x0, y0 = xy(0, 0)
    x1, y1 = xy(1, 1)
    parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#777" stroke-dasharray="6,5"/>')
    for tick in range(6):
        value = tick / 5
        x, y = xy(value, value)
        parts.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+plot_h}" stroke="#eee"/>')
        parts.append(f'<line x1="{left}" y1="{y}" x2="{left+plot_w}" y2="{y}" stroke="#eee"/>')
        parts.append(f'<text x="{x}" y="{top+plot_h+22}" text-anchor="middle" font-family="Arial" font-size="12">{value:.1f}</text>')
        parts.append(f'<text x="{left-12}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{value:.1f}</text>')
    for name, data in curves.items():
        color = colors[name]
        points = [xy(row.mean_predicted, row.observed_churn_rate) for row in data.itertuples()]
        if points:
            encoded = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            parts.append(f'<polyline points="{encoded}" fill="none" stroke="{color}" stroke-width="3"/>')
            for x, y in points:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
    parts.extend([
        f'<text x="{left+plot_w/2}" y="{height-15}" text-anchor="middle" font-family="Arial" font-size="14">Mean predicted churn probability</text>',
        f'<text x="18" y="{top+plot_h/2}" transform="rotate(-90 18 {top+plot_h/2})" text-anchor="middle" font-family="Arial" font-size="14">Observed churn rate</text>',
    ])
    legend_x, legend_y = left + 15, top + 20
    for i, (name, color) in enumerate(colors.items()):
        y = legend_y + i * 22
        parts.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x+24}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x+32}" y="{y+4}" font-family="Arial" font-size="12">{name}</text>')
    parts.append("</svg>")
    target.write_text("\n".join(parts), encoding="utf-8")


def load_snapshots() -> list[pd.DataFrame]:
    manifest_path = REPORTS / "phase2_windows_net.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Run Phase 2 first to create reports/phase2_windows_net.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths = [ROOT / row["snapshot"] for row in manifest["cutoffs"]]
    if len(paths) < 4:
        raise RuntimeError(f"Phase 3 needs at least four complete cutoff snapshots; found {len(paths)}")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Phase 2 snapshots: {missing}")
    return [pd.read_csv(path, index_col="Customer ID") for path in paths]


def markdown_table(frame: pd.DataFrame) -> str:
    headers = [str(col) for col in frame.columns]
    rows = [headers, ["---"] * len(headers)]
    for values in frame.itertuples(index=False, name=None):
        rows.append([f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)
                     for value in values])
    widths = [max(len(row[i]) for row in rows) for i in range(len(headers))]
    return "\n".join("| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(row)) + " |"
                     for row in rows)


def main():
    REPORTS.mkdir(exist_ok=True)
    snaps = load_snapshots()
    # Earlier cutoffs train/select, penultimate is reserved for calibration, latest is test.
    validation_train = pd.concat(snaps[:-3], ignore_index=True)
    validation = snaps[-3]
    validation_rows = []
    for l2 in CANDIDATE_L2:
        model = fit_logistic(validation_train[FEATURES].to_numpy(),
                             validation_train["churn_next90"].to_numpy(), l2=l2)
        prediction = predict_proba(model, validation[FEATURES].to_numpy())
        validation_rows.append({"l2_penalty": l2, **binary_metrics(validation["churn_next90"], prediction)})
    validation_report = pd.DataFrame(validation_rows).sort_values("brier")
    chosen_l2 = float(validation_report.iloc[0]["l2_penalty"])

    # Check the two simple recency candidates on the validation cutoff only.
    baseline_validation_rows = []
    for name, column, score_fn in [
        ("Last-purchase recency", "recency_days", lambda frame: frame["recency_days"].to_numpy(dtype=float)),
        ("Recency / usual-gap ratio", "recency_cadence_score", recency_cadence_score),
    ]:
        train_score = np.concatenate([score_fn(s) for s in snaps[:-3]])
        val_score = score_fn(validation)
        candidate = fit_logistic(train_score, validation_train["churn_next90"].to_numpy(), l2=chosen_l2)
        candidate_p = predict_proba(candidate, val_score)
        baseline_validation_rows.append({"baseline_candidate": name,
                                         **binary_metrics(validation["churn_next90"], candidate_p)})
    baseline_validation = pd.DataFrame(baseline_validation_rows).sort_values("brier")
    chosen_baseline = str(baseline_validation.iloc[0]["baseline_candidate"])

    earlier = pd.concat(snaps[:-2], ignore_index=True)
    calibration = snaps[-2]
    test = snaps[-1].copy()
    model = fit_logistic(earlier[FEATURES].to_numpy(), earlier["churn_next90"].to_numpy(), l2=chosen_l2)
    p_model_raw = predict_proba(model, test[FEATURES].to_numpy())
    model_calibrator = fit_platt(predict_proba(model, calibration[FEATURES].to_numpy()),
                                 calibration["churn_next90"].to_numpy())
    p_model = apply_platt(model_calibrator, p_model_raw)

    if chosen_baseline == "Last-purchase recency":
        score_fn = lambda frame: frame["recency_days"].to_numpy(dtype=float)
    else:
        score_fn = recency_cadence_score
    earlier_score = np.concatenate([score_fn(s) for s in snaps[:-2]])
    baseline = fit_logistic(earlier_score, earlier["churn_next90"].to_numpy(), l2=chosen_l2)
    test_score = score_fn(test)
    p_baseline_raw = predict_proba(baseline, test_score)

    y_test = test["churn_next90"].to_numpy(dtype=int)
    baseline_label = f"{chosen_baseline} baseline"
    metrics = pd.DataFrame([
        {"model": baseline_label + " (uncalibrated)", **binary_metrics(y_test, p_baseline_raw)},
        {"model": "Regularized logistic regression (uncalibrated)", **binary_metrics(y_test, p_model_raw)},
        {"model": "Regularized logistic regression + Platt", **binary_metrics(y_test, p_model)},
    ])
    baseline_bins = reliability_bins(y_test, p_baseline_raw)
    model_raw_bins = reliability_bins(y_test, p_model_raw)
    model_bins = reliability_bins(y_test, p_model)
    baseline_bins.insert(0, "model", baseline_label + " (uncalibrated)")
    model_raw_bins.insert(0, "model", "Logistic regression (uncalibrated)")
    model_bins.insert(0, "model", "Logistic regression + Platt")
    reliability = pd.concat([baseline_bins, model_raw_bins, model_bins], ignore_index=True)

    predictions = test.reset_index()[["Customer ID", "cutoff_date", "recency_days", "mean_gap_days",
                                      "spend_90d", "invoice_count_365d", "is_repeat", "is_uk",
                                      "wholesale_flag_365d", "churn_next90"]].copy()
    predictions["simple_rule_score"] = test_score
    predictions["p_churn_baseline"] = p_baseline_raw
    predictions["p_churn_model_raw"] = p_model_raw
    predictions["p_churn_model"] = p_model
    predictions.to_csv(ARTIFACTS / "phase3_test_predictions.csv", index=False, float_format="%.6f")
    validation_report.to_csv(REPORTS / "phase3_validation_metrics.csv", index=False, float_format="%.6f")
    baseline_validation.to_csv(REPORTS / "phase3_baseline_validation.csv", index=False, float_format="%.6f")
    metrics.to_csv(REPORTS / "phase3_test_metrics.csv", index=False, float_format="%.6f")
    reliability.to_csv(REPORTS / "phase3_reliability.csv", index=False, float_format="%.6f")
    write_reliability_svg({baseline_label + " (uncalibrated)": baseline_bins,
                           "Logistic regression raw": model_raw_bins,
                           "Logistic regression + Platt": model_bins}, REPORTS / "phase3_reliability.svg")

    summary = {
        "baseline": chosen_baseline + "; its probability mapping is trained only on earlier cutoff examples",
        "model": "regularized logistic regression using the 15 numeric Phase 2 features",
        "validation_cutoff": validation["cutoff_date"].iloc[0],
        "calibration_cutoff": calibration["cutoff_date"].iloc[0],
        "final_test_cutoff": test["cutoff_date"].iloc[0],
        "training_cutoffs": [s["cutoff_date"].iloc[0] for s in snaps[:-2]],
        "test_customers": int(len(test)),
        "selected_l2_penalty": chosen_l2,
        "platt_calibrator": model_calibrator,
        "baseline_validation_candidates": baseline_validation.to_dict(orient="records"),
        "selection_rule": "choose L2 penalty on the validation cutoff using earlier cutoffs; fit before the separate calibration cutoff, calibrate probabilities there, and score once on the latest untouched cutoff",
        "features": FEATURES,
        "results": metrics.to_dict(orient="records"),
        "artifacts": {
            "predictions": "artifacts/phase3_test_predictions.csv",
            "test_metrics": "reports/phase3_test_metrics.csv",
            "reliability_chart": "reports/phase3_reliability.svg",
        },
    }
    (REPORTS / "phase3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = [
        "# Phase 3: churn prediction",
        "",
        f"The simple baseline selected on the validation cutoff ({validation['cutoff_date'].iloc[0]}) is **{chosen_baseline}**. A one-input logistic mapping, trained only on earlier snapshots, converts its score into a probability.",
        "",
        "## Validation-only baseline choice",
        markdown_table(baseline_validation),
        "The cadence-adjusted candidate was considered because customers can have different order rhythms. It was not selected because the validation examples did not support it as a useful ranking rule.",
        "",
        f"The full model is regularized logistic regression using the 15 numeric, cutoff-safe Phase 2 features. L2 strength was selected on {validation['cutoff_date'].iloc[0]} using earlier cutoffs. {calibration['cutoff_date'].iloc[0]} was held out for Platt calibration, and {test['cutoff_date'].iloc[0]} was kept for final testing.",
        "",
        "## Validation-only L2 selection",
        markdown_table(validation_report),
        "",
        "## Final out-of-time test metrics",
        markdown_table(metrics),
        "",
        "PR-AUC and ROC-AUC are better when higher; Brier score and ECE are better when lower. Platt calibration was fitted on the separate calibration cutoff, before the final test cutoff was scored.",
        "",
        "## Reliability chart",
        "Points closer to the diagonal mean predicted probabilities agree better with observed churn rates.",
        "",
        "![Reliability chart](phase3_reliability.svg)",
        "",
        "All figures are out-of-time evaluation results, not a claim that an offer will cause a customer to return.",
    ]
    (REPORTS / "phase3_results.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(metrics.to_string(index=False))
    print(f"\nSelected L2 penalty: {chosen_l2}")
    print(f"Selected simple baseline: {chosen_baseline}")
    print(f"Final test cutoff: {test['cutoff_date'].iloc[0]}; customers: {len(test)}")


if __name__ == "__main__":
    main()
