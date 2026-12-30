# Phase 4, Policy C: expected value

Rank customers using `predicted churn probability × 25% save rate × 30% margin × spend − $15`. Select only positive-value customers, with a maximum of 429 under the 10% budget cap.

Customer selection uses predicted churn probabilities, not the future test labels. The labels are used afterward to estimate historical test-window profit.

## Results
| Spend measure | Targeted | Expected value total | Estimated test net profit | ROI |
|---|---:|---:|---:|---:|
| spend_90d | 429 | $10,025.38 | $4,423.21 | 68.7% |
| average_invoice_value | 429 | $17,405.33 | $12,788.86 | 198.7% |

The assignment's required spend measure is the last 90 days. Average order value is shown only as an alternate assumption so it can be compared with the user's requested version of A and B.

The 25% save rate is assumed. Historical profit is an estimate, not proof that an offer caused a customer to return.
