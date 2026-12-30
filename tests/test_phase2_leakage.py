"""Phase 2 tests: time windows and post-cutoff data cannot change features."""
import unittest
import numpy as np
import pandas as pd

from src.phase1_prepare import clean, match_cancellations
from src.phase2_backtest import build_features, check_truncation, cutoffs, labels
from src.phase3_model import binary_metrics, fit_logistic, predict_proba, recency_cadence_score
from src.phase3_boosting import fit_boosting, predict_boosting
from src.phase4_policy_c import select_policy_c


def sample_transactions():
    rows = [
        ["100", "10001", "product", 5, pd.Timestamp("2011-02-01"), 10.0, "100", "United Kingdom"],
        ["101", "10001", "product", -5, pd.Timestamp("2011-03-05"), 10.0, "100", "United Kingdom"],
        ["200", "10002", "product", 2, pd.Timestamp("2011-02-10"), 8.0, "200", "France"],
        # Future purchase is only a label; it must not alter the customer's past features.
        ["201", "10002", "product", 1, pd.Timestamp("2011-04-01"), 8.0, "200", "France"],
    ]
    raw = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"])
    raw["revenue"] = raw["Quantity"] * raw["Price"]
    return clean(raw)[0]


class Phase2LeakageTest(unittest.TestCase):
    def test_future_rows_do_not_change_as_of_features(self):
        tx = sample_transactions()
        alloc = match_cancellations(tx)
        cutoff = pd.Timestamp("2011-03-01")
        full = build_features(tx, alloc, cutoff, mode="as_of")
        truncated = tx.loc[tx["InvoiceDate"] < cutoff].copy()
        past = build_features(truncated, match_cancellations(truncated), cutoff, mode="as_of")
        pd.testing.assert_frame_equal(full, past)

    def test_late_cancellation_is_not_used_in_as_of_features(self):
        tx = sample_transactions()
        alloc = match_cancellations(tx)
        cutoff = pd.Timestamp("2011-03-01")
        as_of = build_features(tx, alloc, cutoff, mode="as_of")
        strict = build_features(tx, alloc, cutoff, mode="strict")
        self.assertEqual(float(as_of.loc[100, "spend_365d"]), 50.0)
        self.assertNotIn(100, strict.index)  # the future cancellation makes its only sale vanish in strict mode

    def test_future_purchase_changes_label_only(self):
        tx = sample_transactions()
        alloc = match_cancellations(tx)
        cutoff = pd.Timestamp("2011-03-01")
        features = build_features(tx, alloc, cutoff, mode="as_of")
        outcome = labels(tx, alloc, cutoff, features.index)
        self.assertEqual(int(outcome.loc[200]), 0)  # customer 200 buys in next 90 days
        self.assertEqual(int(outcome.loc[100]), 1)  # customer 100 does not

    def test_cutoffs_are_ordered_and_label_windows_do_not_overlap(self):
        tx = sample_transactions()
        dates = cutoffs(tx)
        self.assertEqual(len(dates), 6)
        for earlier, later in zip(dates, dates[1:]):
            self.assertLessEqual(earlier + pd.Timedelta(days=90), later)

    def test_full_dataset_leakage_check(self):
        tx = sample_transactions()
        self.assertGreater(check_truncation(tx, match_cancellations(tx), pd.Timestamp("2011-03-01")), 0)

    def test_recency_cadence_baseline_accounts_for_usual_gap(self):
        frame = pd.DataFrame({"recency_days": [100.0, 100.0], "mean_gap_days": [25.0, 120.0]})
        scores = recency_cadence_score(frame)
        self.assertGreater(scores[0], scores[1])

    def test_logistic_model_outputs_probabilities_and_metrics(self):
        x = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([0, 0, 1, 1])
        model = fit_logistic(x, y, l2=0.01)
        p = predict_proba(model, x)
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        self.assertLess(p[0], p[-1])
        result = binary_metrics(y, p)
        self.assertAlmostEqual(result["roc_auc"], 1.0)
        self.assertAlmostEqual(result["pr_auc"], 1.0)

    def test_gradient_boosting_outputs_probabilities(self):
        x = np.array([[i, i % 3] for i in range(12)], dtype=float)
        y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        model = fit_boosting(x, y, n_estimators=3)
        p = predict_boosting(model, x)
        self.assertEqual(len(p), len(y))
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_policy_c_keeps_only_positive_value_within_budget(self):
        customers = pd.DataFrame({
            "Customer ID": [1, 2, 3], "p_churn_model": [0.9, 0.5, 0.99],
            "spend_90d": [1000.0, 2000.0, 0.0], "churn_next90": [1, 0, 1],
        })
        selected = select_policy_c(customers, budget=30, spend_column="spend_90d")
        self.assertEqual(list(selected["Customer ID"]), [2, 1])
        self.assertTrue((selected["expected_net_value"] > 0).all())


if __name__ == "__main__":
    unittest.main()
