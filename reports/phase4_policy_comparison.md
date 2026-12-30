# Phase 4: compare retention policies

Final test cutoff: 2011-09-11. The 10% cap allows at most 429 customers, at $15 each (budget $6,435). All three policies use the same final test customers, 90-day spend, margin and assumed save rate.

## Policy results
| policy | ranking | targeted | offer_cost_total | test_churners_in_selected | predicted_value_total | estimated_test_net_profit | ROI |
|---|---|---|---|---|---|---|---|
| A | Recency | 429 | 6,435.00 | 309 | n/a | -6,435.00 | -1.00 |
| B | Churn probability | 429 | 6,435.00 | 323 | n/a | -6,433.35 | -1.00 |
| C | Expected value | 429 | 6,435.00 | 152 | 10,025.38 | 4,423.21 | 0.69 |

A ranks by days since purchase; B ranks by model churn probability; C ranks by predicted expected net value and skips customers whose value is zero or below. Future labels are only used after selection to calculate historical test profit.

## Bootstrap 95% intervals
| comparison | low_95 | high_95 |
|---|---|---|
| A | -7,035.00 | -5,835.00 |
| B | -7,016.71 | -5,863.35 |
| C | 2,455.01 | 6,705.29 |
| C minus A | 8,809.66 | 13,210.11 |
| C minus B | 8,770.39 | 13,160.14 |

These intervals resample test customers (5,000 draws, fixed seed 42) while keeping each policy's selected list fixed. They show customer-sampling uncertainty; they do not include uncertainty in the model, save-rate assumption, or margin.

## Policy C sensitivity
The full grid is in `phase4_policy_c_sensitivity.csv`; it recalculates C's ranking for each setting.

| assumed_save_rate | 20% | 30% | 40% | 50% |
|---|---|---|---|---|
| 5% | -46.18 | -12.80 | -56.31 | -18.00 |
| 10% | -56.31 | 47.99 | 477.44 | 1,117.71 |
| 15% | 47.99 | 863.04 | 2,251.57 | 4,423.21 |
| 20% | 477.44 | 2,251.57 | 5,147.09 | 8,042.61 |
| 25% | 1,117.71 | 4,423.21 | 8,042.61 | 11,662.02 |
| 30% | 2,251.57 | 6,594.85 | 10,938.14 | 15,281.42 |
| 35% | 3,699.33 | 8,766.49 | 13,833.66 | 18,900.82 |
| 40% | 5,147.09 | 10,938.14 | 16,729.18 | 22,520.23 |

At the 30% margin and this selected list, the retrospective break-even save rate is about 14.8%. This is a historical arithmetic threshold, not a measured campaign response rate.

Under the stated assumptions, Policy C's estimated test profit is $4,423.21. The largest risk is that 25% save rate is assumed. A randomized holdout is needed to find out whether the offer actually changes customer behavior.
