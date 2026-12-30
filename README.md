# Customer retention assignment

This project cleans UCI Online Retail II, builds point-in-time churn snapshots, compares churn models, and evaluates three budgeted retention policies. The Streamlit app reads precomputed test predictions; it does not train a model when a visitor opens the page.

## Phase 1–4 results

- Four eligible, non-overlapping 90-day cutoff windows; every cutoff has a complete 365-day history and complete future label window.
- Logistic regression with a separate Platt calibration fold is the selected model. On the final test window it achieved PR-AUC 0.715, ROC-AUC 0.765, and Brier 0.220. Gradient boosting was compared on the same folds and was slightly weaker overall.
- Under the assignment assumptions and last-90-day spend, policy C (expected value) estimated +$4,423.21 net profit, versus losses for A and B.
- The 25% save rate is assumed, not measured from a campaign.
- The live app includes a reliability curve, customer-segment audit, and a bootstrap range for the default policy comparison.

See [Phase 1 data quality](reports/phase1_data_quality.md), [Phase 2 cutoff manifest and leakage results](reports/phase2_windows_net.json), [Phase 3 results](reports/phase3_results.md), [algorithm comparison](reports/phase3_algorithm_comparison.md), and the consolidated [Phase 4 policy comparison](reports/phase4_policy_comparison.md). The older per-policy files show how A, B, and C were first calculated; the consolidated report is the current apples-to-apples comparison and includes bootstrap ranges and Policy C sensitivity.

## Run the app locally

Install dependencies and start the app:

```bash
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app needs `artifacts/phase3_test_predictions.csv`. This small, precomputed file is included with the project outputs. The raw workbook and large intermediate transaction tables are not needed to serve the app.

## Rebuild the data and model

Place the downloaded workbook at `online+retail+ii/online_retail_II.xlsx`, then run:

```bash
python src/phase1_prepare.py
python src/phase2_backtest.py
python src/phase3_model.py
python src/phase3_boosting.py
python -m unittest tests/test_phase2_leakage.py -v
```

Phase 1 and 2 write clean transactions, the eligible cutoff manifest, customer snapshots, and leakage reports under `artifacts/` and `reports/`. Phase 3 reads only snapshots listed in that manifest, writes the precomputed predictions, and reserves a separate cutoff for probability calibration.

To regenerate the Phase 4 comparison from the saved Phase 2 and Phase 3 outputs, run:

```bash
python src/phase4_compare.py
```

This writes the policy comparison, customer-bootstrap intervals, and Policy C assumption sensitivity under `reports/`.

## Deploy on Streamlit Community Cloud

Push the project files to a GitHub repository, create a Streamlit Community Cloud app from that repository, and set the main file to `app/streamlit_app.py`. Keep `requirements.txt` and `artifacts/phase3_test_predictions.csv` in the repository. Verify the public app link in a private browser window.

## Important interpretation

Policy profit is a historical estimate that assumes a 25% save rate. It is not evidence that an offer caused a customer to return. A randomized holdout campaign is needed to measure that effect.
