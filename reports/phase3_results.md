# Phase 3: churn prediction

The simple baseline selected on the validation cutoff (2011-03-15) is **Last-purchase recency**. A one-input logistic mapping, trained only on earlier snapshots, converts its score into a probability.

## Validation-only baseline choice
| baseline_candidate        | base_rate | pr_auc | roc_auc | brier  | ece    |
| ---                       | ---       | ---    | ---     | ---    | ---    |
| Last-purchase recency     | 0.6253    | 0.7845 | 0.7175  | 0.2252 | 0.1361 |
| Recency / usual-gap ratio | 0.6253    | 0.6517 | 0.5008  | 0.2398 | 0.0901 |
The cadence-adjusted candidate was considered because customers can have different order rhythms. It was not selected because the validation examples did not support it as a useful ranking rule.

The full model is regularized logistic regression using the 15 numeric, cutoff-safe Phase 2 features. L2 strength was selected on 2011-03-15 using earlier cutoffs. 2011-06-13 was held out for Platt calibration, and 2011-09-11 was kept for final testing.

## Validation-only L2 selection
| l2_penalty | base_rate | pr_auc | roc_auc | brier  | ece    |
| ---        | ---       | ---    | ---     | ---    | ---    |
| 0.0010     | 0.6253    | 0.8214 | 0.7753  | 0.1920 | 0.1150 |
| 0.0100     | 0.6253    | 0.8196 | 0.7733  | 0.1932 | 0.1174 |
| 0.1000     | 0.6253    | 0.8164 | 0.7704  | 0.1954 | 0.1179 |
| 1.0000     | 0.6253    | 0.8155 | 0.7691  | 0.2044 | 0.1016 |

## Final out-of-time test metrics
| model                                          | base_rate | pr_auc | roc_auc | brier  | ece    |
| ---                                            | ---       | ---    | ---     | ---    | ---    |
| Last-purchase recency baseline (uncalibrated)  | 0.4918    | 0.6583 | 0.7066  | 0.2626 | 0.2023 |
| Regularized logistic regression (uncalibrated) | 0.4918    | 0.7153 | 0.7645  | 0.2331 | 0.1894 |
| Regularized logistic regression + Platt        | 0.4918    | 0.7153 | 0.7645  | 0.2199 | 0.1529 |

PR-AUC and ROC-AUC are better when higher; Brier score and ECE are better when lower. Platt calibration was fitted on the separate calibration cutoff, before the final test cutoff was scored.

## Reliability chart
Points closer to the diagonal mean predicted probabilities agree better with observed churn rates.

![Reliability chart](phase3_reliability.svg)

All figures are out-of-time evaluation results, not a claim that an offer will cause a customer to return.
