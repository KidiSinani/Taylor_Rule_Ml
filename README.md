# Taylor Rule vs. ML Reaction Function

Replicates and extends the classic comparison of the OLS-estimated Taylor
(1993) rule against ML-based reaction functions (Random Forest, XGBoost) for
the US effective Fed Funds Rate, evaluated on US quarterly data from 1960Q1
through 2026Q1.

## Summary of findings

All models — calibrated Taylor rule, unrestricted OLS, Random Forest, and
XGBoost — fail substantially out-of-sample after 2007: every model produces
a negative test R². This is driven by the zero lower bound (ZLB) regime,
which decoupled the policy rate from the macroeconomic state in ways no
model trained on 1960–2007 data could anticipate. XGBoost edges out
unrestricted OLS on test RMSE (3.63 vs. 3.76), but the gap is narrow and
should not be read as evidence of systematic ML superiority. Full
methodology, results, and discussion are in `reports/report.md` (also
available as a typeset PDF via the included LaTeX source).

## Project scope and design

This project was scoped, directed, and reviewed by me: the choice of Taylor
Rule vs. ML as the comparison, the train/test split rationale (2008 as the
ZLB structural break), the decision to use Random Forest + XGBoost rather
than a hand-rolled neural net, and the interpretation of why every model
fails out-of-sample are my analytical judgments. I reviewed and approved
every methodological assumption logged in `reports/assumptions.md`, and
caught and directed the correction of a data-leakage bug (the original OLS
specification was inadvertently fit on test-period data, inflating its
apparent out-of-sample performance — see the assumptions log for the
before/after).

The implementation — data pipeline, model fitting code, and report drafting —
was built using Claude Code, directed through a set of task-specific
subagents I configured for this project (a data-acquisition agent, a
modeling agent, a skeptical validation agent that checks for lookahead bias
and overfitting, and a report-writing agent). This is a standard modern
workflow for accelerating implementation while keeping methodological
decisions under direct human review.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

You'll need a free FRED API key (https://fred.stlouisfed.org/docs/api/api_key.html):

```bash
export FRED_API_KEY="your_key_here"
```

## Running the pipeline

```bash
python src/data_pipeline.py
python src/taylor_rule.py
python src/ml_models.py
python src/evaluation.py
```

This reproduces `data/processed/macro_data.csv`, `data/processed/predictions.csv`,
`data/processed/feature_importance.csv`, and `reports/model_metrics.md`.

## Project structure

```
Taylor_Rule_ML/
├── data/
│   ├── raw/                # untouched FRED pulls
│   └── processed/          # cleaned/merged data + model predictions
├── src/                     # pipeline code (data, models, evaluation)
├── reports/
│   ├── assumptions.md       # every modeling assumption, logged with rationale
│   ├── model_metrics.md     # train/test/full-sample metrics for all models
│   └── report.md            # full write-up: data, methodology, results, discussion
└── figures/                 # plots referenced by the report
```

## Data sources

FRED series: `FEDFUNDS` (effective Fed Funds Rate), `CPIAUCSL` (CPI),
`GDPC1` (real GDP), `GDPPOT` (CBO real potential GDP).
