# Does Machine Learning Improve on the Taylor Rule? Evidence from US Monetary Policy, 1960–2026

---

## Introduction

The Taylor Rule, proposed by John Taylor in his 1993 paper "Discretion versus Policy Rules in Practice," offers a parsimonious description of how the Federal Reserve sets the federal funds rate (FFR) in response to two macroeconomic gaps: the deviation of inflation from its target and the deviation of real output from potential. Despite its simplicity—two coefficients, one intercept—the rule has proven a durable empirical benchmark for evaluating monetary policy. Its attraction lies precisely in its interpretability: every coefficient carries a clean economic meaning, and deviations from the rule invite explanation.

The central question of this paper is whether flexible machine-learning models—specifically a Random Forest and an XGBoost regressor—can improve on OLS estimation of the Taylor Rule when evaluated truly out-of-sample on the post-2007 period. The 2008 financial crisis introduced the zero lower bound (ZLB) on nominal interest rates, followed by a decade of near-zero rates, unconventional policy, and ultimately the most rapid tightening cycle since the 1980s. These structural shifts make the post-2008 period a severe test of any in-sample reaction function. The short answer is that ML models offer negligible improvement over unrestricted OLS, and all models fail substantially in the test period—not because of model misspecification, but because the policy regime changed in ways no training-sample pattern can anticipate.

---

## Data

All data are drawn from the Federal Reserve Bank of St. Louis FRED database using direct API access. Four series are used: FEDFUNDS (Effective Federal Funds Rate, monthly), CPIAUCSL (CPI for All Urban Consumers, monthly), GDPC1 (Real GDP, chained 2017 dollars, quarterly), and GDPPOT (CBO Real Potential GDP, chained 2017 dollars, quarterly). The sample runs from 1960-Q1 through 2026-Q1, yielding 265 quarterly observations in the raw panel.

The FFR is computed as the quarterly mean of monthly FEDFUNDS values. Inflation is the 12-month percentage change in CPIAUCSL averaged across the three months of each quarter; this year-over-year transformation removes seasonal noise while preserving trend. The output gap is constructed as 100 × (GDPC1 − GDPPOT) / GDPPOT, the standard textbook definition. The inflation gap is defined as inflation minus a 2% target, applied uniformly across the full sample. This is a modelling convenience: the Fed formally adopted 2% as its PCE inflation target only in January 2012, and applying the same target to the high-inflation 1970s and 1980s overstates the inflation gap for those decades. A piecewise target would be a natural robustness check. A further caveat applies to GDPPOT: the CBO revises its potential GDP estimates infrequently, and this analysis uses the current-vintage series rather than real-time estimates, which introduces an optimistic bias in the output gap for the most recent quarters.

---

## Methodology

**OLS Taylor Rule.** Two OLS specifications are estimated. The calibrated Taylor (1993) rule is entirely mechanical—no estimation is performed—and is given by FFR = r\* + π + 0.5(π − π\*) + 0.5y, with r\* = 2.0% and π\* = 2.0% hardcoded. The unrestricted OLS regresses the FFR on a constant, the inflation gap, and the output gap: FFR = β₀ + β₁(π − π\*) + β₂y + ε. Both inflation and inflation_gap are perfectly collinear (the latter is a constant shift of the former), so only the inflation gap enters as a regressor to avoid rank deficiency. The unrestricted OLS is estimated on training data only (1960-Q1 through 2007-Q4, 192 observations) with HC3 heteroskedasticity-robust standard errors. Predictions for the post-2008 period are generated from training-sample coefficients, ensuring that OLS test-set metrics are true out-of-sample and directly comparable to the ML models.

**Machine-learning models.** Both the Random Forest (RF) and XGBoost models use the same two features—inflation_gap and output_gap—lagged one quarter to prevent lookahead bias: the FOMC at time t responds to data released before the meeting, which reflects the prior quarter's observations. The train/test cutoff is 2008-Q1, producing a training set of 191 observations (after the lag drops one row) and a test set of 73 observations through 2026-Q1. Hyperparameters are tuned on an inner validation set covering 1998-Q1 through 2007-Q4 (the final 40 quarters of the training period). An eight-configuration grid search selected max_depth = 4, min_samples_leaf = 20, and n_estimators = 500 for the RF. For XGBoost, a seven-configuration search with early stopping (30 rounds) selected max_depth = 2, learning_rate = 0.10, subsample = 0.8, and n_estimators = 55.

**Evaluation.** All models are evaluated on RMSE, MAE, and R² on the training set, test set, and full sample. Because the test period encompasses the ZLB episode (2009–2015), the post-COVID hiking cycle (2022–2023), and subsequent easing (2024–2025), a single aggregate test RMSE conflates several distinct sub-regimes; residual patterns are discussed qualitatively.

---

## Results

All four models fail to explain out-of-sample variation in the test period by conventional R² standards: every model produces a negative test R², indicating that a simple mean prediction would outperform any of them in the post-2008 sample. This is the headline finding, and it demands an economic explanation rather than a methodological one.

| Model | RMSE Train | MAE Train | R² Train | RMSE Test | MAE Test | R² Test | RMSE Full | MAE Full | R² Full |
|---|---|---|---|---|---|---|---|---|---|
| OLS Taylor (calibrated) | 3.1486 | 2.3408 | 0.0628 | 4.2926 | 3.1718 | −4.9891 | 3.5013 | 2.5697 | 0.0465 |
| OLS Unrestricted | 2.1228 | 1.6167 | 0.5740 | 3.7600 | 3.2063 | −3.5949 | 2.6757 | 2.0546 | 0.4432 |
| Random Forest | 2.1182 | 1.5886 | 0.5771 | 3.7876 | 3.2087 | −3.6628 | 2.6857 | 2.0366 | 0.4410 |
| XGBoost | 1.5084 | 1.1451 | 0.7855 | 3.6320 | 3.0507 | −3.2875 | 2.3008 | 1.6720 | 0.5897 |

XGBoost produces the lowest test RMSE (3.63) and the least negative test R² (−3.29), followed closely by unrestricted OLS (3.76, −3.59) and RF (3.79, −3.66). The calibrated Taylor rule is a distant fourth on every metric. The difference between XGBoost and unrestricted OLS on the test set is 0.13 RMSE points—modest relative to the absolute error levels. On the training set, XGBoost's advantage is more pronounced (RMSE 1.51 versus OLS's 2.12), reflecting its greater in-sample flexibility.

Feature importances confirm that the inflation gap dominates the reaction function: the RF assigns it an importance of 0.958 versus 0.042 for the output gap; XGBoost assigns 0.795 versus 0.205. The output gap receives somewhat more weight in XGBoost, consistent with that model's shallower trees finding marginal interaction structure that the RF smooths over.

The estimated unrestricted OLS coefficients deviate substantially from the Taylor (1993) calibration. The intercept is 4.18 (versus the Taylor-implied 5.0); the inflation gap coefficient is 0.857 (versus the calibration value of 1.5); and the output gap coefficient is 0.015 (versus 0.5). The near-zero estimated output gap coefficient is the most striking discrepancy.

Inspection of the predictions file illustrates where all models diverge most sharply from the actual FFR. In 2008-Q4, the actual FFR had already fallen to 0.51% while the RF predicted 7.43% and XGBoost predicted 6.99%. By 2009-Q3, with the actual rate at 0.16%, the RF still predicted 3.07% and XGBoost 5.88%—errors of roughly 3 to 5 percentage points that reflect the unprecedented ZLB constraint no model had encountered in training. The pattern recurs in 2020-Q2: the actual FFR collapsed to 0.06%, but the RF predicted 3.50% and XGBoost 4.00%. In the opposite direction, through late 2021 and into 2022, all models predicted large positive rates that the FOMC was slow to deliver, generating large residuals of the opposite sign.

---

## Discussion

The near-universal failure of all models in the test period has a single dominating explanation: the effective lower bound on nominal interest rates. From 2009 through 2015 and again in 2020–2021, the Federal Reserve held rates near zero while macroeconomic conditions—particularly the high and rising inflation of 2021–2022—would have prescribed substantially positive rates under any pre-crisis reaction function. No regression or tree-based model trained on 1960–2007 data has any mechanism to reproduce a rate of 0.09% when the inflation gap is simultaneously large and positive. The ZLB is a qualitative regime break, not a parameter shift amenable to interpolation.

The near-zero estimated OLS coefficient on the output gap (0.015 versus the Taylor calibration of 0.5) admits two interpretations. First, the FOMC may have responded primarily to inflation rather than to real activity over the 1960–2007 training period, particularly during the Great Moderation (1984–2007) when the output gap was persistently small and variation across quarters was limited. Second, the output gap here uses final-vintage CBO potential GDP, not the real-time estimates the FOMC actually observed; final-vintage revisions often substantially alter the output gap, which could attenuate its estimated coefficient toward zero by reducing its in-sample variance relative to what the FOMC was responding to.

The information asymmetry between OLS and ML specifications should be acknowledged. The OLS Taylor rule uses contemporaneous inflation and output gap—consistent with the assumption that the FOMC has access to some current-quarter data at meetings. The ML models use one-quarter-lagged features to prevent lookahead bias, giving OLS a modest systematic informational advantage in training. On the test set, where neither specification can anticipate the ZLB, the distinction is less consequential but still confounds a clean apples-to-apples comparison of in-sample fit. The HC3 standard errors used for OLS correct for heteroskedasticity but not autocorrelation; HAC (Newey-West) standard errors would be more appropriate for quarterly policy rate residuals and could affect inference on the output gap coefficient. XGBoost's n_estimators was chosen by early stopping on only 40 inner-validation observations, a fold small enough that the selection itself carries meaningful uncertainty.

---

## Conclusion

This analysis replicates the Taylor (1993) rule on US quarterly data from 1960-Q1 to 2026-Q1 and benchmarks it against Random Forest and XGBoost models using the same macroeconomic inputs. The central result is not that ML outperforms OLS but that all models fail substantially out-of-sample: every model produces a negative test R², driven by the post-2008 ZLB regime in which the effective lower bound decoupled the policy rate from the macroeconomic state in ways no training-sample pattern can capture. Among estimated models, XGBoost achieves the lowest test RMSE (3.63 versus 3.76 for unrestricted OLS), but the gap is narrow and should not be taken as evidence of systematic ML superiority—it is better described as XGBoost slightly less badly missing the ZLB period, primarily because its deeper in-sample fit anchors predictions closer to zero when lagged inflation_gap is near zero. Feature importances confirm the primacy of the inflation gap (RF: 0.958, XGBoost: 0.795), while the output gap's near-zero OLS coefficient warrants further investigation using real-time data vintages. Future work should consider ZLB-aware models such as censored regression or shadow-rate specifications, time-varying estimates of the equilibrium real rate r\*, and real-time rather than final-vintage data to mitigate measurement error in the output gap.

---

*Source files: `reports/model_metrics.md`, `reports/assumptions.md`, `data/processed/predictions.csv`, `data/processed/feature_importance.csv`, `src/taylor_rule.py`, `src/ml_models.py`.*
