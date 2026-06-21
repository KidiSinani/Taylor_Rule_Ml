# Taylor Rule vs. ML Reaction Function

## Project goal
Replicate and extend the classic "Taylor Rule re-evaluated with ML" benchmark:
1. Estimate the standard Taylor (1993) rule via OLS on US data (FRED).
2. Fit Random Forest and XGBoost models on the same inputs (inflation, inflation
   gap, output gap) to predict the effective Fed Funds Rate (FFR).
3. Compare OLS vs. ML out-of-sample, identify where/why they diverge
   (esp. 1991, 2001, 2008, 2020 recessions / ZLB periods).
4. Extract feature importance from the ML models and interpret economically.
5. Produce a paper-style PDF report (intro, data, methodology, results,
   discussion, conclusion) suitable for a portfolio / informal "mini-paper."

## Data
- Source: FRED (via `fredapi` or `pandas_datareader`), NOT Kaggle scrapes — direct
  API access ensures we use vintage-correct identifiers.
- Series needed: FEDFUNDS (effective fed funds rate), CPIAUCSL or PCEPI (inflation),
  GDPC1 + GDPPOT (real GDP and potential GDP, for output gap).
- Frequency: quarterly, 1960-present (or as far back as series allow).
- Inflation target: assume 2% post-1995ish; note this assumption explicitly,
  do not hardcode silently.

## Conventions
- All code in `src/`, one .py module per pipeline stage (data, taylor_rule,
  ml_models, evaluation, report_figures).
- Notebooks in `notebooks/` are for exploration only — final pipeline must run
  as scripts (`python src/run_pipeline.py`) for reproducibility.
- No fabricated data, no silently-imputed missing values — flag and document.
- Train/test split must be time-based (no shuffling) — this is a time series.
- Every assumption (inflation target, output gap method, lag structure) gets
  one line in `reports/assumptions.md`.

## Subagents available (in .claude/agents/)
- data-pipeline: pulls and cleans FRED data, computes output gap
- model-builder: implements OLS Taylor rule + RF/XGBoost models
- backtest-validator: checks for lookahead bias, overfitting, leakage
- numbers-runner: runs scripts, reports only errors/anomalies
- report-writer: synthesizes results into the final paper-style report

## Style
- Kidi prefers LaTeX Beamer Metropolis theme for any presentation output.
- Final report should read like a short applied econ paper, not a blog post.
