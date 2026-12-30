"""Phase 4, Policy C: target positive expected-value customers first."""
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


def expected_value(customers: pd.DataFrame, spend_column: str) -> pd.Series:
    """Expected net value per customer using Phase 3 churn probability."""
    return customers["p_churn_model"] * SAVE_RATE * MARGIN * customers[spend_column] - COST


def select_policy_c(customers: pd.DataFrame, budget: float, spend_column: str,
                    cost: float = COST) -> pd.DataFrame:
    """Keep only positive-value customers, highest expected value first, within budget."""
    if cost <= 0:
        raise ValueError("offer cost must be positive")
    count = min(int(budget // cost), len(customers))
    ranked = customers.copy()
    ranked["expected_net_value"] = expected_value(ranked, spend_column)
    return ranked.loc[ranked["expected_net_value"] > 0].sort_values(
        ["expected_net_value", "Customer ID"], ascending=[False, True], kind="mergesort"
    ).head(count).copy()


def profit_contribution(selected: pd.DataFrame, spend_column: str) -> pd.Series:
    """Historical test-window contribution, using actual label only after selection."""
    return selected["churn_next90"] * SAVE_RATE * MARGIN * selected[spend_column] - COST


def summarize_selection(selected: pd.DataFrame, label: str, spend_column: str) -> dict:
    spent = float(len(selected) * COST)
    profit = float(profit_contribution(selected, spend_column).sum())
    return {
        "variant": label,
        "spend_measure": spend_column,
        "customers_targeted": int(len(selected)),
        "offer_cost_each": COST,
        "total_offer_cost": spent,
        "predicted_expected_value_total": float(selected["expected_net_value"].sum()),
        "average_predicted_churn_probability": float(selected["p_churn_model"].mean()) if len(selected) else None,
        "churners_targeted": int(selected["churn_next90"].sum()),
        "estimated_test_net_profit": profit,
        "roi": profit / spent if spent else 0.0,
    }


def main():
    REPORTS.mkdir(exist_ok=True)
    customers = pd.read_csv(PREDICTIONS)
    snapshot = pd.read_csv(FINAL_SNAPSHOT)
    customers = customers.merge(snapshot[["Customer ID", "average_invoice_value"]],
                                on="Customer ID", how="left", validate="one_to_one")
    target_count = int(len(customers) * BUDGET_SHARE)
    budget = target_count * COST

    last90 = select_policy_c(customers, budget, "spend_90d")
    average_order = select_policy_c(customers, budget, "average_invoice_value")
    last90.to_csv(ARTIFACTS / "phase4_policy_c_last90_selected_v1.csv", index=False, float_format="%.6f")
    average_order.to_csv(ARTIFACTS / "phase4_policy_c_average_order_selected_v1.csv", index=False, float_format="%.6f")
    summaries = [
        summarize_selection(last90, "C: expected value using prior 90-day spend", "spend_90d"),
        summarize_selection(average_order, "C sensitivity: expected value using average order value", "average_invoice_value"),
    ]
    result = {
        "test_cutoff": customers["cutoff_date"].iloc[0],
        "test_customers": int(len(customers)),
        "budget_share_cap": BUDGET_SHARE,
        "maximum_customers": target_count,
        "maximum_budget": budget,
        "save_rate": SAVE_RATE,
        "gross_margin": MARGIN,
        "selections": summaries,
        "selection_uses_future_labels": False,
        "profit_note": "actual test labels are used only for historical profit evaluation; the 25% save rate is assumed, not measured by an experiment",
        "assignment_note": "prior 90-day spend is the required main result; average order value is an alternate sensitivity",
    }
    (REPORTS / "phase4_policy_c_summary_v1.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    report = [
        "# Phase 4, Policy C: expected value",
        "",
        f"Rank customers using `predicted churn probability × 25% save rate × 30% margin × spend − $15`. Select only positive-value customers, with a maximum of {target_count:,} under the 10% budget cap.",
        "",
        "Customer selection uses predicted churn probabilities, not the future test labels. The labels are used afterward to estimate historical test-window profit.",
        "",
        "## Results",
        "| Spend measure | Targeted | Expected value total | Estimated test net profit | ROI |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summaries:
        report.append(f"| {row['spend_measure']} | {row['customers_targeted']} | ${row['predicted_expected_value_total']:,.2f} | ${row['estimated_test_net_profit']:,.2f} | {row['roi']:.1%} |")
    report.extend([
        "",
        "The assignment's required spend measure is the last 90 days. Average order value is shown only as an alternate assumption so it can be compared with the user's requested version of A and B.",
        "",
        "The 25% save rate is assumed. Historical profit is an estimate, not proof that an offer caused a customer to return.",
    ])
    (REPORTS / "phase4_policy_c_results.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
