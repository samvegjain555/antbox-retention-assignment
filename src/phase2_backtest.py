"""Phase 2: eligible cutoff snapshots, 90-day labels and zero-leakage proof."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

try:  # Supports both `python src/phase2_backtest.py` and package imports in tests.
    from .phase1_prepare import match_cancellations, net_sales
except ImportError:
    from phase1_prepare import match_cancellations, net_sales

ROOT = Path(__file__).resolve().parents[1]
TX_PATH = ROOT / "artifacts" / "transactions_clean_net.csv"
OUT = ROOT / "artifacts"
REPORTS = ROOT / "reports"
HORIZON_DAYS = 90
LOOKBACK_DAYS = 365
N_CUTOFFS = 6


def cutoffs(tx: pd.DataFrame, n: int = N_CUTOFFS, horizon_days: int = HORIZON_DAYS) -> list[pd.Timestamp]:
    """Return spaced cutoffs with a complete feature lookback and label horizon."""
    if tx.empty:
        raise ValueError("Cannot create cutoffs from an empty transaction table")
    if n < 2 or horizon_days <= 0:
        raise ValueError("n must be at least 2 and horizon_days must be positive")
    first_day = tx["InvoiceDate"].min().normalize()
    end = tx["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    earliest = first_day + pd.Timedelta(days=LOOKBACK_DAYS)
    latest = end - pd.Timedelta(days=horizon_days)
    if earliest > latest:
        raise ValueError("Dataset does not cover a full 365-day lookback plus a 90-day label horizon")
    candidates = [latest - pd.Timedelta(days=(n - 1 - i) * horizon_days) for i in range(n)]
    eligible = [cutoff for cutoff in candidates if cutoff >= earliest]
    if len(eligible) < 2:
        raise ValueError("At least two complete chronological cutoffs are required")
    return eligible


def build_features(tx: pd.DataFrame, alloc: pd.DataFrame, cutoff: pd.Timestamp,
                   mode: str = "as_of") -> pd.DataFrame:
    """Use only sales in the prior year; as_of mode only applies known cancellations."""
    if mode not in {"as_of", "strict"}:
        raise ValueError("mode must be 'as_of' or 'strict'")
    cutoff = pd.Timestamp(cutoff)
    start = cutoff - pd.Timedelta(days=LOOKBACK_DAYS)
    known_before = None if mode == "strict" else cutoff
    sales = net_sales(tx, alloc, start, cutoff, cancels_known_before=known_before)
    if sales.empty:
        return pd.DataFrame(index=pd.Index([], name="Customer ID"))
    group = sales.groupby("Customer ID")
    orders = sales.groupby(["Customer ID", "Invoice"], as_index=False)["InvoiceDate"].min()
    order_dates = orders.groupby("Customer ID")["InvoiceDate"]
    recent_sales = sales.loc[sales["InvoiceDate"] >= cutoff - pd.Timedelta(days=90)]
    recent_group = recent_sales.groupby("Customer ID")

    features = pd.DataFrame(index=group.size().index)
    first_date, last_date = group["InvoiceDate"].min(), group["InvoiceDate"].max()
    features["recency_days"] = (cutoff - last_date).dt.total_seconds() / 86400
    features["tenure_days"] = (cutoff - first_date).dt.total_seconds() / 86400
    features["invoice_count_365d"] = order_dates.size()
    features["spend_365d"] = group["net_revenue"].sum()
    features["spend_90d"] = recent_group["net_revenue"].sum()
    features["invoice_count_90d"] = recent_group["Invoice"].nunique()
    features[["spend_90d", "invoice_count_90d"]] = features[["spend_90d", "invoice_count_90d"]].fillna(0)
    features["average_invoice_value"] = features["spend_365d"] / features["invoice_count_365d"]
    gaps = (order_dates.max() - order_dates.min()).dt.total_seconds() / 86400
    features["mean_gap_days"] = (gaps / (features["invoice_count_365d"] - 1)).where(
        features["invoice_count_365d"] > 1, LOOKBACK_DAYS)
    features["unique_products_365d"] = group["StockCode"].nunique()
    features["country_count_365d"] = group["Country"].nunique()
    features["latest_country_as_of_cutoff"] = group["Country"].last()
    features["is_repeat"] = (features["invoice_count_365d"] > 1).astype(int)
    features["is_uk"] = features["latest_country_as_of_cutoff"].eq("United Kingdom").astype(int)

    cancellations = tx.loc[tx["is_cancel"] & (tx["InvoiceDate"] >= start) & (tx["InvoiceDate"] < cutoff)]
    cancel_group = cancellations.groupby("Customer ID")
    features["cancellations_365d"] = cancel_group["Invoice"].nunique().reindex(features.index, fill_value=0)
    features["cancelled_value_365d"] = (-cancel_group["revenue"].sum()).reindex(features.index, fill_value=0)
    # A descriptive slice flag only; keep these customers in the snapshots.
    features["wholesale_flag_365d"] = (features["spend_365d"] > features["spend_365d"].quantile(0.99)).astype(int)
    features.index.name = "Customer ID"
    return features


def labels(tx: pd.DataFrame, alloc: pd.DataFrame, cutoff: pd.Timestamp,
           customers: pd.Index) -> pd.Series:
    """1 means no net purchase in [cutoff, cutoff+90d); 0 means returned."""
    end = pd.Timestamp(cutoff) + pd.Timedelta(days=HORIZON_DAYS)
    purchases = net_sales(tx, alloc, pd.Timestamp(cutoff), end, cancels_known_before=end)
    returned = set(purchases["Customer ID"].unique())
    return pd.Series((~customers.isin(returned)).astype("int8"), index=customers, name="churn_next90")


def snapshot(tx: pd.DataFrame, alloc: pd.DataFrame, cutoff: pd.Timestamp,
             mode: str = "as_of") -> pd.DataFrame:
    features = build_features(tx, alloc, cutoff, mode)
    features["churn_next90"] = labels(tx, alloc, cutoff, features.index)
    features["cutoff_date"] = pd.Timestamp(cutoff).strftime("%Y-%m-%d")
    features["feature_mode"] = mode
    return features


def check_truncation(tx: pd.DataFrame, alloc: pd.DataFrame, cutoff: pd.Timestamp) -> int:
    """Drop all post-cutoff records and prove as-of features stay identical."""
    past = tx.loc[tx["InvoiceDate"] < cutoff].copy()
    full_features = build_features(tx, alloc, cutoff, mode="as_of")
    past_features = build_features(past, match_cancellations(past), cutoff, mode="as_of")
    pd.testing.assert_frame_equal(full_features, past_features)
    return len(full_features)


def strict_sensitivity(tx: pd.DataFrame, alloc: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
    """Report the effect of excluding sales later cancelled, as the brief can be read literally."""
    as_of = build_features(tx, alloc, cutoff, mode="as_of")
    strict = build_features(tx, alloc, cutoff, mode="strict")
    assert strict.index.isin(as_of.index).all()
    if not strict.empty:
        assert (strict["spend_365d"] <= as_of.loc[strict.index, "spend_365d"] + 1e-8).all()
    return {"cutoff": str(pd.Timestamp(cutoff).date()), "as_of_customers": len(as_of),
            "strict_customers": len(strict), "customers_removed_by_strict": len(as_of) - len(strict),
            "as_of_spend_365d": float(as_of["spend_365d"].sum()),
            "strict_spend_365d": float(strict["spend_365d"].sum())}


def main():
    REPORTS.mkdir(exist_ok=True)
    tx = pd.read_csv(TX_PATH, parse_dates=["InvoiceDate"], dtype={"Invoice": "string", "StockCode": "string",
                                                                   "Customer ID": "int64", "Country": "string"})
    alloc = match_cancellations(tx)
    dates = cutoffs(tx)
    windows, leakage_rows, sensitivity_rows = [], [], []
    for cutoff in dates:
        if cutoff - pd.Timedelta(days=LOOKBACK_DAYS) < tx["InvoiceDate"].min().normalize():
            raise AssertionError(f"Incomplete 365-day feature history at {cutoff.date()}")
        if cutoff + pd.Timedelta(days=HORIZON_DAYS) > tx["InvoiceDate"].max().normalize() + pd.Timedelta(days=1):
            raise AssertionError(f"Incomplete 90-day label window at {cutoff.date()}")
        asof = snapshot(tx, alloc, cutoff, mode="as_of")
        strict = snapshot(tx, alloc, cutoff, mode="strict")
        asof.to_csv(OUT / f"phase2_asof_snapshot_{cutoff:%Y%m%d}.csv", index=True)
        strict_sensitivity_info = strict_sensitivity(tx, alloc, cutoff)
        strict_sensitivity_info["as_of_churn_rate"] = float(asof["churn_next90"].mean())
        strict_sensitivity_info["strict_churn_rate"] = float(strict["churn_next90"].mean()) if len(strict) else None
        sensitivity_rows.append(strict_sensitivity_info)
        leakage_rows.append({"cutoff": str(cutoff.date()), "as_of_features_identical_after_truncation":
                             check_truncation(tx, alloc, cutoff)})
        windows.append({
            "cutoff": str(cutoff.date()),
            "feature_window_start_inclusive": str((cutoff - pd.Timedelta(days=LOOKBACK_DAYS)).date()),
            "feature_window_end_exclusive": str(cutoff.date()),
            "label_window_start_inclusive": str(cutoff.date()),
            "label_window_end_exclusive": str((cutoff + pd.Timedelta(days=HORIZON_DAYS)).date()),
            "active_customers": int(len(asof)),
            "returned_next90": int((asof["churn_next90"] == 0).sum()),
            "churned_next90": int(asof["churn_next90"].sum()),
            "churn_rate": float(asof["churn_next90"].mean()),
            "snapshot": f"artifacts/phase2_asof_snapshot_{cutoff:%Y%m%d}.csv",
        })
    # Adjacent label windows share no timestamps: [cutoff, cutoff+90) then [next cutoff, ...).
    for earlier, later in zip(dates, dates[1:]):
        assert earlier + pd.Timedelta(days=HORIZON_DAYS) <= later, "label windows overlap"
    pd.DataFrame(leakage_rows).to_csv(REPORTS / "phase2_leakage_proof_net.csv", index=False)
    pd.DataFrame(sensitivity_rows).to_csv(REPORTS / "phase2_cancellation_sensitivity_net.csv", index=False)
    result = {
        "active_customer_definition": "at least one net purchase in the 365 days before the cutoff",
        "churn_definition": "no net purchase in the next 90 days",
        "feature_windows": "365-day lookback, cutoff exclusive; main mode applies only cancellations known by cutoff",
        "label_windows": "90-day horizon, cutoff inclusive and end exclusive",
        "cutoff_eligibility": "only cutoffs with a complete 365-day feature lookback and 90-day future label horizon are retained",
        "main_cancellation_mode": "as_of",
        "strict_sensitivity": "also exported; it removes pre-cutoff sales cancelled after the cutoff, which follows one literal reading of the brief but uses future information",
        "training_snapshot": windows[0]["snapshot"],
        "final_out_of_time_test_snapshot": windows[-1]["snapshot"],
        "cutoffs": windows,
        "leakage_checks": leakage_rows,
        "strict_sensitivity_file": "reports/phase2_cancellation_sensitivity_net.csv",
    }
    (REPORTS / "phase2_windows_net.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
