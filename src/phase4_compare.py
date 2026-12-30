"""Fairly compare Phase 4 policies and quantify assumption uncertainty.

Run after the Phase 3 prediction and Phase 2 final snapshot files exist:
    python src/phase4_compare.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
PREDICTIONS = ARTIFACTS / "phase3_test_predictions.csv"
SNAPSHOT = ARTIFACTS / "phase2_asof_snapshot_20110911.csv"

COST = 15.0
MARGIN = 0.30
SAVE_RATE = 0.25
BUDGET_SHARE = 0.10
BOOTSTRAPS = 5000
SEED = 42


def load_customers() -> pd.DataFrame:
    p = pd.read_csv(PREDICTIONS)
    s = pd.read_csv(SNAPSHOT)
    d = p.merge(s[["Customer ID", "average_invoice_value"]], on="Customer ID",
                how="left", validate="one_to_one")
    required = {"Customer ID", "cutoff_date", "recency_days", "spend_90d",
                "churn_next90", "p_churn_model", "average_invoice_value"}
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f"Missing required input columns: {sorted(missing)}")
    if d["Customer ID"].duplicated().any():
        raise ValueError("Customer IDs must be unique in the final test table")
    return d


def select(d: pd.DataFrame, policy: str, budget: float, cost: float,
           margin: float, save_rate: float, spend_col: str) -> np.ndarray:
    cap = min(int(budget // cost), len(d))
    if policy == "A":
        ranked = d.sort_values(["recency_days", "Customer ID"], ascending=[False, True], kind="mergesort")
    elif policy == "B":
        ranked = d.sort_values(["p_churn_model", "Customer ID"], ascending=[False, True], kind="mergesort")
    else:
        ev = d["p_churn_model"] * save_rate * margin * d[spend_col] - cost
        ranked = d.assign(_ev=ev)
        ranked = ranked[ranked["_ev"] > 0].sort_values(["_ev", "Customer ID"],
                                                        ascending=[False, True], kind="mergesort")
    return ranked.index[:cap].to_numpy()


def contribution(d: pd.DataFrame, chosen: np.ndarray, cost: float,
                 margin: float, save_rate: float, spend_col: str) -> np.ndarray:
    hit = d.index.isin(chosen)
    return np.where(hit, d["churn_next90"].to_numpy() * save_rate * margin *
                    d[spend_col].to_numpy() - cost, 0.0)


def policy_table(d: pd.DataFrame, budget: float, spend_col: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows, vectors = [], {}
    for policy, label in [("A", "Recency"), ("B", "Churn probability"), ("C", "Expected value")]:
        chosen = select(d, policy, budget, COST, MARGIN, SAVE_RATE, spend_col)
        vec = contribution(d, chosen, COST, MARGIN, SAVE_RATE, spend_col)
        vectors[policy] = vec
        spent = len(chosen) * COST
        profit = float(vec.sum())
        rows.append({"policy": policy, "ranking": label, "targeted": len(chosen),
                     "offer_cost_total": spent,
                     "test_churners_in_selected": int(d.loc[chosen, "churn_next90"].sum()),
                     "predicted_value_total": float((d.loc[chosen, "p_churn_model"] * SAVE_RATE * MARGIN *
                                                       d.loc[chosen, spend_col] - COST).sum()) if policy == "C" else None,
                     "estimated_test_net_profit": profit,
                     "ROI": profit / spent if spent else 0.0})
    return pd.DataFrame(rows), vectors


def bootstrap_ci(vectors: dict[str, np.ndarray], n: int = BOOTSTRAPS) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    keys = list(vectors)
    # Paired customer resampling keeps policy-to-policy differences comparable.
    draws = {k: np.empty(n) for k in [*keys, "C minus A", "C minus B"]}
    size = len(vectors["A"])
    for i in range(n):
        ix = rng.integers(0, size, size)
        for k in keys:
            draws[k][i] = vectors[k][ix].sum()
        draws["C minus A"][i] = draws["C"][i] - draws["A"][i]
        draws["C minus B"][i] = draws["C"][i] - draws["B"][i]
    return pd.DataFrame([{"comparison": k, "low_95": np.quantile(v, .025),
                          "high_95": np.quantile(v, .975)} for k, v in draws.items()])


def sensitivity(d: pd.DataFrame, budget: float) -> pd.DataFrame:
    rows = []
    for margin in [.20, .30, .40, .50]:
        for save in [.05, .10, .15, .20, .25, .30, .35, .40]:
            chosen = select(d, "C", budget, COST, margin, save, "spend_90d")
            profit = contribution(d, chosen, COST, margin, save, "spend_90d").sum()
            rows.append({"gross_margin": margin, "assumed_save_rate": save,
                         "targeted": len(chosen), "estimated_test_net_profit": float(profit)})
    return pd.DataFrame(rows)


def slice_audit(d: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Show how Policy C's fixed-setting target list behaves across customer slices."""
    chosen = select(d, "C", budget, COST, MARGIN, SAVE_RATE, "spend_90d")
    targeted = d.index.isin(chosen)
    per_customer = contribution(d, chosen, COST, MARGIN, SAVE_RATE, "spend_90d")
    definitions = [
        ("Wholesale (top 1%)", "wholesale_flag_365d", 1),
        ("Retail", "wholesale_flag_365d", 0),
        ("Repeat customers", "is_repeat", 1),
        ("Single-order customers", "is_repeat", 0),
        ("United Kingdom", "is_uk", 1),
        ("International", "is_uk", 0),
    ]
    rows = []
    for label, column, value in definitions:
        mask = d[column].eq(value).to_numpy()
        segment = d.loc[mask]
        rows.append({"segment": label, "customers": int(mask.sum()),
                     "churn_rate": float(segment["churn_next90"].mean()) if len(segment) else None,
                     "mean_predicted_churn": float(segment["p_churn_model"].mean()) if len(segment) else None,
                     "C_targeted": int((targeted & mask).sum()),
                     "C_estimated_test_profit": float(per_customer[mask].sum())})
    return pd.DataFrame(rows)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    d = load_customers().reset_index(drop=True)
    cap = int(len(d) * BUDGET_SHARE)
    budget = cap * COST
    table, vectors = policy_table(d, budget, "spend_90d")
    ci = bootstrap_ci(vectors)
    sens = sensitivity(d, budget)
    slices = slice_audit(d, budget)
    gross_on_churners = float((d.loc[d.index.isin(select(d, "C", budget, COST, MARGIN,
                                                       SAVE_RATE, "spend_90d")), "churn_next90"] *
                                d.loc[d.index.isin(select(d, "C", budget, COST, MARGIN,
                                                          SAVE_RATE, "spend_90d")), "spend_90d"]).sum() * MARGIN)
    c_profit = float(table.loc[table.policy == "C", "estimated_test_net_profit"].iloc[0])
    c_break_even = float(COST * table.loc[table.policy == "C", "targeted"].iloc[0] / gross_on_churners) if gross_on_churners else None

    table.to_csv(REPORTS / "phase4_policy_comparison.csv", index=False, float_format="%.6f")
    ci.to_csv(REPORTS / "phase4_bootstrap_intervals.csv", index=False, float_format="%.6f")
    sens.to_csv(REPORTS / "phase4_policy_c_sensitivity.csv", index=False, float_format="%.6f")
    slices.to_csv(REPORTS / "phase4_policy_c_slices.csv", index=False, float_format="%.6f")
    policy_records = table.astype(object).where(pd.notna(table), None).to_dict(orient="records")
    summary = {"test_cutoff": str(d["cutoff_date"].iloc[0]), "test_customers": len(d),
               "budget_share": BUDGET_SHARE, "max_customers": cap, "offer_cost": COST,
               "gross_margin": MARGIN, "assumed_save_rate": SAVE_RATE,
               "spend_measure": "net spend in the prior 90 days (assignment default)",
               "policies": policy_records,
               "bootstrap_replicates": BOOTSTRAPS, "bootstrap_seed": SEED,
               "bootstrap_intervals": ci.to_dict(orient="records"),
               "policy_c_break_even_save_rate_at_30pct_margin": c_break_even,
               "caveat": "Retrospective estimates under an assumed save rate; bootstrap intervals cover customer sampling only, not uncertainty in model or business assumptions."}
    (REPORTS / "phase4_comparison_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    def md_table(frame: pd.DataFrame) -> str:
        cols = [str(c) for c in frame.columns]
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for row in frame.itertuples(index=False, name=None):
            vals = ["n/a" if pd.isna(v) else (f"{v:,.2f}" if isinstance(v, (float, np.floating)) else str(v)) for v in row]
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    report = ["# Phase 4: compare retention policies", "",
              f"Final test cutoff: {d['cutoff_date'].iloc[0]}. The 10% cap allows at most {cap:,} customers, at ${COST:.0f} each (budget ${budget:,.0f}). All three policies use the same final test customers, 90-day spend, margin and assumed save rate.", "",
              "## Policy results", md_table(table), "",
              "A ranks by days since purchase; B ranks by model churn probability; C ranks by predicted expected net value and skips customers whose value is zero or below. Future labels are only used after selection to calculate historical test profit.", "",
              "## Bootstrap 95% intervals", md_table(ci), "",
              f"These intervals resample test customers ({BOOTSTRAPS:,} draws, fixed seed {SEED}) while keeping each policy's selected list fixed. They show customer-sampling uncertainty; they do not include uncertainty in the model, save-rate assumption, or margin.", "",
              "## Policy C sensitivity", "The full grid is in `phase4_policy_c_sensitivity.csv`; it recalculates C's ranking for each setting.", "",
              md_table(sens.assign(assumed_save_rate=sens["assumed_save_rate"].map(lambda x: f"{x:.0%}"),
                                   gross_margin=sens["gross_margin"].map(lambda x: f"{x:.0%}"))
                       .pivot(index="assumed_save_rate", columns="gross_margin", values="estimated_test_net_profit")
                       .reindex([f"{x:.0%}" for x in [.05, .10, .15, .20, .25, .30, .35, .40]])
                       .reindex(columns=[f"{x:.0%}" for x in [.20, .30, .40, .50]])
                       .reset_index()), "",
              "## Customer slice audit", "Policy C is applied to the full test population first. This table then separates the selected customers and historical profit by segment; small slices should be read cautiously.", "",
              md_table(slices), "",
              (f"At the 30% margin and this selected list, the retrospective break-even save rate is about {c_break_even:.1%}. " if c_break_even is not None else "Break-even save rate could not be computed. ") + "This is a historical arithmetic threshold, not a measured campaign response rate.", "",
              "## Business recommendation", f"Choose Policy C for a controlled pilot: it estimates ${c_profit:,.2f} net profit on this held-out test window under the assignment's default assumptions. Its expected-value ranking considers churn risk and customer spend together, while A and B spend the budget on customers with negative estimated value. The main risk is the unverified 25% save rate, so run a randomized holdout before scaling the offer."]
    (REPORTS / "phase4_policy_comparison.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print((REPORTS / "phase4_policy_comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
