"""Phase 4, Policy B: rank by the Phase 3 predicted churn probability."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
PREDICTIONS = ARTIFACTS / "phase3_test_predictions.csv"
FINAL_SNAPSHOT = ARTIFACTS / "phase2_asof_snapshot_20110911.csv"

BUDGET_SHARE = 0.10
COST = 15.0
MARGIN = 0.30
SAVE_RATE = 0.25


def select_policy_b(customers: pd.DataFrame, budget: float, cost: float = COST) -> pd.DataFrame:
    """Select highest predicted churn risk first; actual test labels do not affect ranking."""
    if cost <= 0:
        raise ValueError("offer cost must be positive")
    count = min(int(budget // cost), len(customers))
    return customers.sort_values(
        ["p_churn_model", "Customer ID"], ascending=[False, True], kind="mergesort"
    ).head(count).copy()


def estimate_profit(selected: pd.DataFrame, spend_column: str) -> pd.Series:
    """Historical test estimate: assumed saved margin on true churners minus offer cost."""
    return selected["churn_next90"] * SAVE_RATE * MARGIN * selected[spend_column] - COST


def main():
    REPORTS.mkdir(exist_ok=True)
    customers = pd.read_csv(PREDICTIONS)
    snapshot = pd.read_csv(FINAL_SNAPSHOT)
    customers = customers.merge(snapshot[["Customer ID", "average_invoice_value"]],
                                on="Customer ID", how="left", validate="one_to_one")
    target_count = int(len(customers) * BUDGET_SHARE)
    budget = target_count * COST
    selected = select_policy_b(customers, budget)
    selected["profit_last90"] = estimate_profit(selected, "spend_90d")
    selected["profit_average_order"] = estimate_profit(selected, "average_invoice_value")
    selected.to_csv(ARTIFACTS / "phase4_policy_b_selected_v1.csv", index=False, float_format="%.6f")

    summary = {
        "policy": "B: rank by predicted churn probability",
        "ranking_rule": "sort p_churn_model descending; break ties by Customer ID ascending",
        "test_cutoff": customers["cutoff_date"].iloc[0],
        "test_customers": int(len(customers)),
        "budget_share": BUDGET_SHARE,
        "customers_targeted": int(len(selected)),
        "offer_cost": COST,
        "total_offer_cost": float(len(selected) * COST),
        "save_rate": SAVE_RATE,
        "gross_margin": MARGIN,
        "churners_targeted": int(selected["churn_next90"].sum()),
        "average_predicted_churn_probability": float(selected["p_churn_model"].mean()),
        "estimated_profit_last90_spend": float(selected["profit_last90"].sum()),
        "estimated_profit_average_order": float(selected["profit_average_order"].sum()),
        "average_order_spend_definition": "prior 365-day net spend divided by invoice count",
        "selection_uses_future_labels": False,
        "profit_note": "actual test churn labels are used only after selection; save rate is assumed, not causally measured",
    }
    (REPORTS / "phase4_policy_b_summary_v1.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = [
        "# Phase 4, Policy B: churn-only ranking",
        "",
        f"The model ranked {len(customers):,} final-test customers by `p_churn_model`, highest first. The top {len(selected):,} were selected, matching the 10% budget used for A. The actual churn label was not used to choose customers.",
        "",
        f"Average predicted churn probability among selected customers: {summary['average_predicted_churn_probability']:.1%}. In the historical next-90-day outcome, {summary['churners_targeted']:,} selected customers had the churn label.",
        "",
        "## Estimated net profit under both spend definitions",
        "| Spend definition | Estimated net profit |",
        "|---|---:|",
        f"| Assignment: prior 90-day spend | ${summary['estimated_profit_last90_spend']:,.2f} |",
        f"| Alternate: average order value in prior 365 days | ${summary['estimated_profit_average_order']:,.2f} |",
        "",
        "For each selected customer: `churn label × 25% save rate × 30% margin × spend measure − $15 offer cost`. The average-order result is a sensitivity; the assignment's required spend measure is the prior 90 days.",
    ]
    (REPORTS / "phase4_policy_b_results.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
