# Phase 4, Policy A: days since last purchase

Rank the 4,294 final-test customers by `recency_days` descending and choose the top 429 (10%). This selection uses no future labels. Ties are resolved by Customer ID ascending.

At $15 per offer, total offer cost is $6,435.00. The test label says 309 of the selected customers made no net purchase in the next 90 days.

## Estimated profit under two spend definitions
| Spend definition | Estimated net profit |
|---|---:|
| Assignment: spend in the prior 90 days | $-6,435.00 |
| Alternate: prior 365-day net spend divided by invoice count | $2,405.63 |

For each selected customer, estimated contribution is `churn label × 25% save rate × 30% margin × chosen spend measure − $15 offer cost`. The churn label is used only after selection to evaluate the historical test window.

The average-per-order version is the preferred business sensitivity discussed in this project, but the assignment explicitly asks for last-90-day spend as expected spend. Keep the required result visible and describe the average-per-order value as an alternate assumption.
