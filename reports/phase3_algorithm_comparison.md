# Gradient boosting comparison

A NumPy-only gradient-boosted tree candidate was tested. Each shallow regression tree fits the current logistic residual; learning rate is 0.05, depth is 2, and leaves require at least 80 rows.

## Validation (2011-03-15; trained only on earlier cutoffs)
rounds,base_rate,pr_auc,roc_auc,brier,ece
120,0.6252921926133708,0.8117057468599901,0.7653802158336297,0.1990512955282568,0.1027727194315564
80,0.6252921926133708,0.8096581777428484,0.7605973612560561,0.2052579501303157,0.116177279842058
40,0.6252921926133708,0.7896373443591822,0.7461281125926271,0.21695893109179687,0.1258379593599303

Selected 120 trees using lowest validation Brier. The next cutoff (2011-06-13) fitted Platt calibration; the latest cutoff (2011-09-11) was kept as the final test.

## Final out-of-time test comparison
model,base_rate,pr_auc,roc_auc,brier,ece
Regularized logistic regression + Platt,0.4918490917559385,0.7152657076905963,0.7645008532275088,0.21990880845157848,0.15288238518863526
Gradient boosting (uncalibrated),0.4918490917559385,0.7152591512740495,0.7576070049718079,0.23500128400576994,0.17066102067660857
Gradient boosting + Platt,0.4918490917559385,0.7152591512740495,0.7576070049718079,0.2225758278673779,0.15012090513684517

Higher PR-AUC and ROC-AUC are better; lower Brier is better. Logistic regression remains the main model unless the validation-selected tree model is better on these held-out metrics.
