"""Interactive, precomputed retention-policy comparison for the assignment."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_PATH = ROOT / "artifacts" / "phase3_test_predictions.csv"
DEFAULT_COST = 15.0
DEFAULT_MARGIN = 0.30
DEFAULT_SAVE_RATE = 0.25


@st.cache_data
def load_customers(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def expected_value(customers: pd.DataFrame, cost: float, margin: float,
                   save_rate: float) -> pd.Series:
    return customers["p_churn_model"] * save_rate * margin * customers["spend_90d"] - cost


def select_customers(customers: pd.DataFrame, policy: str, budget: float, cost: float,
                     margin: float, save_rate: float) -> pd.DataFrame:
    if cost <= 0:
        return customers.iloc[0:0].copy()
    count = min(int(budget // cost), len(customers))
    if policy == "A":
        ranked = customers.sort_values(["recency_days", "Customer ID"],
                                       ascending=[False, True], kind="mergesort")
    elif policy == "B":
        ranked = customers.sort_values(["p_churn_model", "Customer ID"],
                                       ascending=[False, True], kind="mergesort")
    else:
        ranked = customers.assign(expected_net_value=expected_value(customers, cost, margin, save_rate))
        ranked = ranked.loc[ranked["expected_net_value"] > 0].sort_values(
            ["expected_net_value", "Customer ID"], ascending=[False, True], kind="mergesort")
    return ranked.head(count).copy()


def evaluate(customers: pd.DataFrame, budget: float, cost: float,
             margin: float, save_rate: float) -> dict:
    results = {}
    for policy in ("A", "B", "C"):
        chosen = select_customers(customers, policy, budget, cost, margin, save_rate)
        spent = len(chosen) * cost
        profit = float((chosen["churn_next90"] * save_rate * margin * chosen["spend_90d"] - cost).sum())
        results[policy] = {
            "targeted": int(len(chosen)),
            "spent": float(spent),
            "net_profit": profit,
            "roi": profit / spent if spent else 0.0,
            "churners_reached": int(chosen["churn_next90"].sum()),
        }
    return results


st.set_page_config(page_title="Who is worth saving?", layout="wide")
st.title("Who is worth saving?")
st.caption("Explore retention policies on the precomputed final test window. No model training runs in the app.")

if not PREDICTIONS_PATH.exists():
    st.error("Predictions file is missing. Add artifacts/phase3_test_predictions.csv and redeploy.")
    st.stop()

customers = load_customers(str(PREDICTIONS_PATH))
test_cutoff = str(customers["cutoff_date"].iloc[0])
default_targets = max(1, int(len(customers) * 0.10))

with st.sidebar:
    st.header("Offer settings")
    cost = st.slider("Offer cost per customer", 1, 100, int(DEFAULT_COST))
    margin = st.slider("Gross margin (%)", 5, 80, int(DEFAULT_MARGIN * 100)) / 100
    save_rate = st.slider("Save rate (%)", 1, 80, int(DEFAULT_SAVE_RATE * 100)) / 100
    max_budget = max(cost, len(customers) * cost)
    default_budget = default_targets * cost
    budget = st.slider("Total budget", 0, max_budget, default_budget, step=cost)

results = evaluate(customers, budget, cost, margin, save_rate)
st.caption(f"Final test cutoff: {test_cutoff} · {len(customers):,} customers · values use the assignment's currency assumptions")

columns = st.columns(3)
policy_names = {
    "A": "Days since last purchase",
    "B": "Predicted churn risk",
    "C": "Expected net value",
}
for column, policy in zip(columns, ("A", "B", "C")):
    result = results[policy]
    column.metric(f"Policy {policy}: {policy_names[policy]}", f"{result['net_profit']:,.0f}",
                  help="Historical test-window estimate using the observed churn label and assumed save rate")
    column.caption(f"ROI {result['roi']:.0%} · {result['targeted']:,} targeted · {result['churners_reached']:,} had the churn label")

chart = pd.DataFrame({"Policy": [f"{k}: {policy_names[k]}" for k in ("A", "B", "C")],
                      "Estimated net profit": [results[k]["net_profit"] for k in ("A", "B", "C")]})
st.subheader("Policy comparison")
st.bar_chart(chart.set_index("Policy"), y="Estimated net profit", color="#8e44ad")
st.dataframe(pd.DataFrame([{"Policy": f"{k}: {policy_names[k]}", **results[k]} for k in ("A", "B", "C")]),
             hide_index=True, width="stretch")

st.subheader("Look up a test customer")
customer_id = st.selectbox("Customer ID", sorted(customers["Customer ID"].astype(int).tolist()))
row = customers.loc[customers["Customer ID"].astype(int) == int(customer_id)].iloc[0]
customer_value = float(expected_value(pd.DataFrame([row]), cost, margin, save_rate).iloc[0])
policy_c_ids = set(select_customers(customers, "C", budget, cost, margin, save_rate)["Customer ID"])
targeted = customer_id in policy_c_ids
one, two, three, four = st.columns(4)
one.metric("Predicted chance of leaving", f"{row['p_churn_model']:.0%}")
two.metric("Spend in prior 90 days", f"{row['spend_90d']:,.2f}")
three.metric("Expected net value", f"{customer_value:,.2f}")
four.metric("Policy C decision", "Target" if targeted else "Skip")
if not targeted:
    st.caption("Skipped because expected value is not positive." if customer_value <= 0 else
               "Positive value, but higher-value customers used the available budget.")

st.info("Profit is an estimate, not a measured campaign effect. It assumes the selected save rate; a randomized holdout would measure the real save rate.")
