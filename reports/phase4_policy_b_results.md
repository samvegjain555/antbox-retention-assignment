# Phase 4, Policy B: churn-only ranking

The model ranked 4,294 final-test customers by `p_churn_model`, highest first. The top 429 were selected, matching the 10% budget used for A. The actual churn label was not used to choose customers.

Average predicted churn probability among selected customers: 91.2%. In the historical next-90-day outcome, 323 selected customers had the churn label.

## Estimated net profit under both spend definitions
| Spend definition | Estimated net profit |
|---|---:|
| Assignment: prior 90-day spend | $-6,433.35 |
| Alternate: average order value in prior 365 days | $-3,282.38 |

For each selected customer: `churn label × 25% save rate × 30% margin × spend measure − $15 offer cost`. The average-order result is a sensitivity; the assignment's required spend measure is the prior 90 days.
