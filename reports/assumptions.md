# Assumptions Log

This file is appended to by `data-pipeline` and other agents whenever a
non-obvious choice is made. Nothing here should be silent — every assumption
that could change the results gets one line.

## Format
- [date/agent] Assumption: ... | Why: ... | Alternative considered: ...

## [2026-06-21 / data-pipeline] Data acquisition assumptions

- [2026-06-21 / data-pipeline] Assumption: Inflation target = 2.0% applied to full series (1960-present). | Why: The Fed formally adopted 2% as its PCE inflation target in January 2012; the 2% figure was already the de-facto benchmark cited by Fed staff from the mid-1990s onward (Taylor 1993 used 2%). Applying it to the pre-1993 period is a modelling convenience that overstates the inflation gap during the 1970s–80s high-inflation era. Any model using inflation_gap pre-1993 should be interpreted with that in mind. | Alternative considered: piecewise target (e.g. 4% pre-1990, 3% 1990-1995, 2% post-1995) — deferred to modelling stage.

- [2026-06-21 / data-pipeline] Assumption: FEDFUNDS resampled to quarterly mean (not end-of-quarter spot). | Why: The monthly FEDFUNDS rate fluctuates within a quarter; the mean better represents the average policy stance during that quarter, consistent with the Taylor Rule literature. | Alternative considered: end-of-quarter value — would introduce within-quarter timing noise.

- [2026-06-21 / data-pipeline] Assumption: Inflation computed as 12-month % change in CPIAUCSL, then averaged to quarterly frequency. | Why: YoY change removes seasonal noise; averaging the three monthly YoY readings to a quarterly figure is smoother than picking one month. | Alternative considered: quarterly log-difference of CPI * 4 (annualised) — more volatile, not used.

- [2026-06-21 / data-pipeline] Assumption: CPIAUCSL fetch starts 1959-01-01 (one year before 1960-Q1) to allow the first 12-month difference to land in 1960-Q1. The warm-up rows are dropped before saving. | Why: YoY computation requires 12 prior monthly observations; without the extra year the series would begin in 1961. | Alternative considered: start in 1960, accept 1961 as first valid inflation obs.

- [2026-06-21 / data-pipeline] Assumption: Output gap = 100*(GDPC1-GDPPOT)/GDPPOT. Both series are CBO vintage-current at fetch time. GDPPOT is CBO's estimate; it is revised less frequently than GDPC1 and does not incorporate real-time data constraints. | Why: This is the standard textbook output gap used in Taylor (1993) and most subsequent empirical work. | Alternative considered: HP-filter trend of GDPC1 — introduces end-of-sample revision bias; deferred to robustness checks.

- [2026-06-21 / data-pipeline] Assumption: Series aligned on QE (quarter-end) convention. GDPC1 and GDPPOT native index converted to QE via resample().last(). | Why: Ensures a single consistent date key across monthly-resampled and native-quarterly series. | Alternative considered: QS (quarter-start) — no material difference; QE chosen to match common FRED download convention.

## [2026-06-21 / model-builder] Modelling assumptions

- [2026-06-21 / model-builder] Assumption: Equilibrium real rate r* = 2.0% (hardcoded). | Why: Taylor (1993) original calibration. The neutral rate has likely drifted lower post-2008 (Holston-Laubach-Williams estimates suggest r* near 0-0.5% in 2020s), but changing r* would alter the baseline comparison. | Alternative considered: time-varying r* from HLW (2017) — deferred to robustness checks.

- [2026-06-21 / model-builder] Assumption: Train/test split at 2008-Q1. Train = 1960-Q1 to 2007-Q4 (191 obs after 1-quarter lag); Test = 2008-Q1 to 2026-Q1 (73 obs). | Why: 2008 marks a structural break — the ZLB became binding for the first time in US history, unconventional policy (QE, forward guidance) replaced the standard rate instrument. Testing on 2008-present evaluates whether pre-crisis patterns generalise to a qualitatively different monetary policy regime. | Alternative considered: 2000 split (dot-com recession) or rolling expanding window — 2008 chosen for its structural-break salience.

- [2026-06-21 / model-builder] Assumption: ML features lagged 1 quarter (t-1) to prevent lookahead bias. | Why: FOMC rate decisions at time t respond to data available before the meeting, which consists of the prior quarter's released figures. Using contemporaneous t features would embed forward-looking information unavailable to the FOMC. OLS Taylor rule is fit on contemporaneous features (standard in the literature) but is noted separately. | Alternative considered: 2-quarter lag — rejected as too conservative given FOMC's real-time data access.

- [2026-06-21 / model-builder] Assumption: Unrestricted OLS specification is FFR = b0 + b1*inflation_gap + b2*output_gap (not including inflation separately). | Why: inflation_gap = inflation - 2.0 exactly (correlation = 1.000), so inflation and inflation_gap are perfectly collinear. Including both would produce a rank-deficient design matrix. The specification FFR = b0 + b1*(pi-pi*) + b2*y is mathematically equivalent to FFR = (b0 + b1*pi*) + b1*pi + b2*y, so b1 estimated here is the total coefficient on inflation (=1+theta in the Taylor parameterisation). | Alternative considered: using inflation instead of inflation_gap — equivalent by reparameterisation of intercept.

- [2026-06-21 / model-builder] Assumption: RF hyperparameters selected via inner validation on 1998-2007 (last 40 quarters of training set). Selected: max_depth=4, min_samples_leaf=20, n_estimators=500, max_features=1.0. | Why: Explicit grid of 8 configs evaluated; max_depth=None (unconstrained) overfit (val RMSE=2.29 vs 2.15 for selected). n_estimators=500 vs 200 produced negligible OOB difference but added stability. | Alternative considered: TimeSeriesSplit cross-validation — inner val-set approach chosen for simplicity and to keep the tuning set contiguous and later in time.

- [2026-06-21 / model-builder] Assumption: XGBoost hyperparameters selected via early stopping on 1998-2007 inner validation set. Selected: max_depth=2, learning_rate=0.10, subsample=0.8, n_estimators=55. | Why: 7 configs evaluated; shallower depth=2 won over depth=3 on val RMSE (1.9908 vs 2.0691). Early stopping with 30 rounds prevents overfitting within the training fold. | Alternative considered: Optuna Bayesian optimisation — manual grid chosen to maintain transparency and avoid silent winner selection.

- [2026-06-21 / model-builder, corrected 2026-06-21] Assumption: Unrestricted OLS is estimated on TRAINING DATA ONLY (1960-Q1 to 2007-Q4, 192 obs). Predictions are generated for the full sample using the train-fit coefficients, so post-2008 OLS metrics are true out-of-sample, matching the ML models. | Why: Full-sample OLS was the original approach but was corrected after validation flagged it as test-set contamination — training on 2008-2026 data gave the OLS an unfair advantage in test-period evaluation. | Alternative considered: full-sample OLS (standard in the literature) — rejected for this project because the central comparison is OLS vs. ML out-of-sample.

