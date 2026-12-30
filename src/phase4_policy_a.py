"""Phase 4, Policy A: rank customers by days since last purchase."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "artifacts" / "phase3_test_predictions.csv"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"

DEFAULT_BUDGET_SHARE = 0.10
DEFAULT_COST = 15.0
DEFAULT_MARGIN = 0.30
DEFAULT_SAVE_RATE = 0.25


def select_policy_a(customers: pd.DataFrame, budget: float, cost: float = DEFAULT_COST,
                    ascending: bool = False) -> pd.DataFrame:
    """Select by recency only; ascending=True selects most recently active customers."""
    if cost <= 0:
        raise ValueError("offer cost must be positive")
    n_targets = min(int(budget // cost), len(customers))
    return customers.sort_values(
        ["recency_days", "Customer ID"], ascending=[ascending, True], kind="mergesort"
    ).head(n_targets).copy()


def add_policy_a_profit(selected: pd.DataFrame, spend_column: str = "spend_90d",
                        cost: float = DEFAULT_COST, margin: float = DEFAULT_MARGIN,
                        save_rate: float = DEFAULT_SAVE_RATE) -> pd.DataFrame:
    """Estimate test-window contribution after targeting, using the observed churn label."""
    out = selected.copy()
    out["estimated_net_profit"] = (
        out["churn_next90"] * save_rate * margin * out[spend_column] - cost
    )
    return out


def main():
    REPORTS.mkdir(exist_ok=True)
    customers = pd.read_csv(PREDICTIONS)
    final_snapshot = pd.read_csv(ARTIFACTS / "phase2_asof_snapshot_20110911.csv")
    customers = customers.merge(final_snapshot[["Customer ID", "average_invoice_value"]],
                                on="Customer ID", how="left", validate="one_to_one")
    n_targets = int(len(customers) * DEFAULT_BUDGET_SHARE)
    budget = n_targets * DEFAULT_COST
    selected = add_policy_a_profit(select_policy_a(customers, budget), spend_column="spend_90d")
    selected.to_csv(ARTIFACTS / "phase4_policy_a_last90_selected_v2.csv", index=False, float_format="%.6f")
    average_order_selected = add_policy_a_profit(select_policy_a(customers, budget),
                                                 spend_column="average_invoice_value")
    average_order_selected.to_csv(ARTIFACTS / "phase4_policy_a_average_order_selected_v1.csv", index=False,
                                  float_format="%.6f")
    summary = {
        "policy": "A: days since last purchase",
        "ranking_rule": "sort recency_days descending; break ties by Customer ID ascending",
        "test_cutoff": customers["cutoff_date"].iloc[0],
        "test_customers": int(len(customers)),
        "budget_share": DEFAULT_BUDGET_SHARE,
        "customers_targeted": int(len(selected)),
        "offer_cost": DEFAULT_COST,
        "total_offer_cost": float(len(selected) * DEFAULT_COST),
        "gross_margin": DEFAULT_MARGIN,
        "save_rate": DEFAULT_SAVE_RATE,
        "churners_targeted": int(selected["churn_next90"].sum()),
        "estimated_net_profit": float(selected["estimated_net_profit"].sum()),
        "roi": float(selected["estimated_net_profit"].sum() / (len(selected) * DEFAULT_COST)) if len(selected) else 0.0,
        "profit_assumption": "for evaluation only: expected saved margin is counted for customers labeled churned; offer cost is paid for every target",
        "selection_uses_future_labels": False,
    }
    (REPORTS / "phase4_policy_a_last90_summary_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    average_summary = {
        "policy_variant": "A descending, average spend per order",
        "ranking_rule": "sort recency_days descending; break ties by Customer ID ascending",
        "test_cutoff": customers["cutoff_date"].iloc[0],
        "test_customers": int(len(customers)),
        "customers_targeted": int(len(average_order_selected)),
        "offer_cost": DEFAULT_COST,
        "total_offer_cost": float(len(average_order_selected) * DEFAULT_COST),
        "spend_definition": "net spend in the prior 365 days divided by invoice count in that window",
        "churners_targeted": int(average_order_selected["churn_next90"].sum()),
        "estimated_net_profit": float(average_order_selected["estimated_net_profit"].sum()),
        "roi": float(average_order_selected["estimated_net_profit"].sum() / (len(average_order_selected) * DEFAULT_COST)) if len(average_order_selected) else 0.0,
        "selection_uses_future_labels": False,
        "assignment_note": "this average-per-order calculation is an extra sensitivity; the brief's main calculation uses last-90-day spend",
    }
    (REPORTS / "phase4_policy_a_average_order_summary_v1.json").write_text(json.dumps(average_summary, indent=2), encoding="utf-8")
    profit_last90 = float(selected["estimated_net_profit"].sum())
    profit_average = float(average_order_selected["estimated_net_profit"].sum())
    report = [
        "# Phase 4, Policy A: days since last purchase",
        "",
        f"Rank the {len(customers):,} final-test customers by `recency_days` descending and choose the top {len(selected):,} (10%). This selection uses no future labels. Ties are resolved by Customer ID ascending.",
        "",
        f"At $15 per offer, total offer cost is ${len(selected) * DEFAULT_COST:,.2f}. The test label says {int(selected['churn_next90'].sum()):,} of the selected customers made no net purchase in the next 90 days.",
        "",
        "## Estimated profit under two spend definitions",
        "| Spend definition | Estimated net profit |",
        "|---|---:|",
        f"| Assignment: spend in the prior 90 days | ${profit_last90:,.2f} |",
        f"| Alternate: prior 365-day net spend divided by invoice count | ${profit_average:,.2f} |",
        "",
        "For each selected customer, estimated contribution is `churn label × 25% save rate × 30% margin × chosen spend measure − $15 offer cost`. The churn label is used only after selection to evaluate the historical test window.",
        "",
        "The average-per-order version is the preferred business sensitivity discussed in this project, but the assignment explicitly asks for last-90-day spend as expected spend. Keep the required result visible and describe the average-per-order value as an alternate assumption.",
    ]
    (REPORTS / "phase4_policy_a_results.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("A, descending, assignment last-90-day spend:")
    print(json.dumps(summary, indent=2))
    print("\nA, descending, average-per-order sensitivity:")
    print(json.dumps(average_summary, indent=2))


if __name__ == "__main__":
    main()
