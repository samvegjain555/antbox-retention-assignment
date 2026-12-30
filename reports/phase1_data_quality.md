# Phase 1: data quality and cleaning

Combined workbook rows: 1,067,371. Rows retained after cleaning: 794,165. Customer table: 5,875 customers.

Every input row is assigned to exactly one removal or keep reason. Row counts and revenue reconcile to the raw input.

| step | rows | revenue |
|---|---:|---:|
| raw input | 1,067,371 | $19,287,250.57 |
| removed: exact duplicate row | 34,335 | $431,716.87 |
| removed: non-product code (postage, fees, manual) | 5,870 | $-71,354.97 |
| removed: zero or negative price | 5,956 | $0.00 |
| removed: zero or missing quantity | 0 | $0.00 |
| removed: cancel invoice with positive quantity | 0 | $0.00 |
| removed: missing Customer ID | 227,045 | $2,568,259.38 |
| kept: sales | 776,579 | $17,068,582.72 |
| kept: cancellations/returns | 17,586 | $-709,953.43 |

Matched 450,259 of 464,292 cancellation units; 14,033 could not be matched to an earlier sale in the file.

Wholesale slice: flag net revenue above the full-period 99th percentile ($26,428.76); keep these customers. Phase 2 recomputes this flag using only information known at each cutoff.

Q4 is October–December. Its descriptive mean monthly net revenue is $818,027.45, compared with $590,690.95 in other months. December 2011 is partial, so this is descriptive and not a causal seasonal estimate.
