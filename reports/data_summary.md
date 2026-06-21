# Data Fetch Summary

Generated: 2026-06-21T10:43:36.906929Z
Script: `src/data_pipeline.py`
Method: `fredapi` (FRED_API_KEY environment variable)

## Raw series fetched

| FRED ID   | Description                                    | First obs      | Last obs       | N obs |
|-----------|------------------------------------------------|----------------|----------------|-------|
| FEDFUNDS  | Effective Federal Funds Rate (monthly)         | 1959-01-01 | 2026-05-01 | 809 |
| CPIAUCSL  | CPI All Urban Consumers (monthly)              | 1959-01-01 | 2026-05-01 | 809 |
| GDPC1     | Real GDP (quarterly, chained 2017 $)           | 1959-01-01 | 2026-01-01 | 269 |
| GDPPOT    | Real Potential GDP, CBO (quarterly)            | 1959-01-01 | 2036-10-01 | 312 |

## Final processed dataset

- Output file: `data/processed/macro_data.csv`
- Columns: `date, ffr, inflation, inflation_gap, output_gap`
- Date range: **1960-03-31 to 2026-03-31**
- Number of observations: **265 quarters**
- Frequency: Quarterly (QE — quarter-end convention)

## Why the series starts on 1960-03-31

The binding constraint is the YoY CPI inflation calculation, which requires
12 prior monthly observations. Raw CPIAUCSL data begins in January 1947, so
the first valid quarterly YoY inflation value aligns to **1960-Q1** (the
first full calendar year after the 1959 warm-up start date). FEDFUNDS monthly
data is available from July 1954, and both GDP series (GDPC1, GDPPOT) begin
in 1949-Q1 and 1949-Q2 respectively. Therefore the YoY inflation lag — not
data availability per se — sets the 1960-Q1 start date.

## Inflation target assumption

A fixed 2% inflation target is applied to the full sample when computing
`inflation_gap`. See `reports/assumptions.md` for the full justification and
caveats regarding pre-1993 interpretation.

## Missing value warnings
- None detected in any core column.

## Raw data files

Saved in `data/raw/`: `FEDFUNDS.csv`, `CPIAUCSL.csv`, `GDPC1.csv`, `GDPPOT.csv`
