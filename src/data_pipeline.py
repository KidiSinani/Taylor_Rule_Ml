"""
data_pipeline.py
================
Pulls FRED macro series needed for the Taylor Rule ML project, computes
derived variables, and writes a clean quarterly dataset to
data/processed/macro_data.csv.

Run from the project root:
    python src/data_pipeline.py

Required environment variable (or set FRED_API_KEY in your shell):
    FRED_API_KEY=<your key>

Series fetched
--------------
FEDFUNDS  : Effective Federal Funds Rate (monthly -> quarterly mean)
CPIAUCSL  : CPI All Urban Consumers (monthly -> YoY % change -> quarterly mean)
GDPC1     : Real GDP (quarterly, chained 2017 dollars)
GDPPOT    : CBO Real Potential GDP (quarterly, chained 2017 dollars)

Derived variables
-----------------
ffr            : quarterly mean of FEDFUNDS
inflation      : YoY % change in CPIAUCSL, averaged to quarterly frequency
inflation_gap  : inflation - 2.0  (2 % target; see assumptions.md)
output_gap     : 100 * (GDPC1 - GDPPOT) / GDPPOT
"""

import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
from fredapi import Fred

# ---------------------------------------------------------------------------
# Paths  (all absolute so the script is safe regardless of cwd)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR      = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR  = PROJECT_ROOT / "reports"

for d in (RAW_DIR, PROCESSED_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV        = PROCESSED_DIR / "macro_data.csv"
ASSUMPTIONS_FILE  = REPORTS_DIR  / "assumptions.md"
DATA_SUMMARY_FILE = REPORTS_DIR  / "data_summary.md"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
INFLATION_TARGET = 2.0   # percent; assumed post-1995 but applied to full series
                          # — see assumptions.md for justification

FRED_SERIES = {
    "FEDFUNDS": "Effective Federal Funds Rate (monthly)",
    "CPIAUCSL": "CPI All Urban Consumers, All Items (monthly)",
    "GDPC1"   : "Real Gross Domestic Product (quarterly, chained 2017 $)",
    "GDPPOT"  : "Real Potential GDP, CBO (quarterly, chained 2017 $)",
}

FETCH_START = "1959-01-01"   # one extra year before 1960 so the first 12-month
                              # CPI difference lands in 1960-Q1

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def get_fred_client() -> Fred:
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        sys.exit(
            "ERROR: FRED_API_KEY environment variable is not set.\n"
            "Obtain a free key at https://fred.stlouisfed.org/docs/api/api_key.html\n"
            "then export FRED_API_KEY=<your_key> before running this script."
        )
    return Fred(api_key=api_key)


def check_missing(series: pd.Series, name: str) -> list[str]:
    """Return a list of gap descriptions; empty list means no gaps."""
    gaps = []
    missing_idx = series[series.isna()].index
    if len(missing_idx) == 0:
        return gaps
    # Group contiguous missing quarters into ranges
    dates = missing_idx.tolist()
    run_start = dates[0]
    prev = dates[0]
    for d in dates[1:]:
        # quarterly index: gap > 1 quarter means non-contiguous
        if (d - prev).days > 100:
            gaps.append(f"{run_start} to {prev}")
            run_start = d
        prev = d
    gaps.append(f"{run_start} to {prev}")
    warning_msg = (
        f"WARNING: {name} has {len(missing_idx)} missing quarter(s): "
        + ", ".join(gaps)
    )
    print(warning_msg, file=sys.stderr)
    return gaps


def append_assumption(text: str) -> None:
    with open(ASSUMPTIONS_FILE, "a") as f:
        f.write(text + "\n")


# ---------------------------------------------------------------------------
# Fetch raw series
# ---------------------------------------------------------------------------

def fetch_raw(fred: Fred) -> dict[str, pd.Series]:
    """Download each FRED series and save raw CSVs. Returns raw pd.Series dict."""
    raw: dict[str, pd.Series] = {}
    for sid, desc in FRED_SERIES.items():
        raw_path = RAW_DIR / f"{sid}.csv"
        if raw_path.exists():
            print(f"  [cache] {sid}: loading from {raw_path}")
            s = pd.read_csv(raw_path, index_col=0, parse_dates=True).squeeze("columns")
        else:
            print(f"  [fetch] {sid}: {desc}")
            s = fred.get_series(sid, observation_start=FETCH_START)
            s.index = pd.to_datetime(s.index)
            s.name = sid
            s.to_csv(raw_path, header=True)
            print(f"          saved -> {raw_path}")
        raw[sid] = s
    return raw


# ---------------------------------------------------------------------------
# Transform series
# ---------------------------------------------------------------------------

def build_ffr(fedfunds: pd.Series) -> pd.Series:
    """Resample monthly FEDFUNDS to quarterly mean (quarter-end index)."""
    ffr = (
        fedfunds
        .resample("QE")
        .mean()
        .rename("ffr")
    )
    return ffr


def build_inflation(cpiaucsl: pd.Series) -> pd.Series:
    """
    Compute YoY % change in CPI (monthly), then resample to quarterly mean.
    YoY = 100 * (CPI_t - CPI_{t-12}) / CPI_{t-12}
    The first 12 monthly observations will be NaN by construction — that is
    expected and not treated as a data gap.
    """
    yoy_monthly = cpiaucsl.pct_change(12) * 100
    yoy_monthly.name = "inflation_monthly"
    inflation = (
        yoy_monthly
        .resample("QE")
        .mean()
        .rename("inflation")
    )
    return inflation


def build_output_gap(gdpc1: pd.Series, gdppot: pd.Series) -> pd.Series:
    """
    Output gap = 100 * (GDPC1 - GDPPOT) / GDPPOT
    Both series are already quarterly; align on their common index first.
    """
    # GDPPOT uses QE convention; GDPC1 may use the same — normalise both
    gdpc1_q  = gdpc1.resample("QE").last()
    gdppot_q = gdppot.resample("QE").last()

    common = gdpc1_q.index.intersection(gdppot_q.index)
    gap = 100.0 * (gdpc1_q.loc[common] - gdppot_q.loc[common]) / gdppot_q.loc[common]
    gap.name = "output_gap"
    return gap


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run() -> None:
    print("=" * 60)
    print("Taylor Rule ML — FRED Data Pipeline")
    print(f"Run timestamp: {datetime.utcnow().isoformat()}Z")
    print("=" * 60)

    fred = get_fred_client()
    print("\n[1/4] Fetching raw series from FRED...")
    raw = fetch_raw(fred)

    print("\n[2/4] Computing derived variables...")
    ffr       = build_ffr(raw["FEDFUNDS"])
    inflation = build_inflation(raw["CPIAUCSL"])
    output_gap = build_output_gap(raw["GDPC1"], raw["GDPPOT"])

    inflation_gap = (inflation - INFLATION_TARGET).rename("inflation_gap")

    print("\n[3/4] Aligning to common quarterly index...")
    # Collect all series on a QE index
    df = pd.DataFrame({
        "ffr"           : ffr,
        "inflation"     : inflation,
        "inflation_gap" : inflation_gap,
        "output_gap"    : output_gap,
    })

    # Drop rows that are all-NaN (typically the 1959 warm-up quarters used
    # only to compute the first YoY inflation value)
    before_drop = len(df)
    df = df.dropna(how="all")
    after_drop  = len(df)
    if before_drop != after_drop:
        print(
            f"  Dropped {before_drop - after_drop} all-NaN rows "
            f"(warm-up period for YoY CPI computation)."
        )

    # Restrict to quarters where every core column is populated
    # (inflation loses the first four quarters due to YoY lag)
    core_cols = ["ffr", "inflation", "inflation_gap", "output_gap"]
    df_full = df[core_cols].dropna(subset=core_cols)
    n_partial = len(df) - len(df_full)
    if n_partial > 0:
        print(
            f"  {n_partial} quarter(s) dropped because at least one core "
            f"column was NaN after the YoY inflation warm-up."
        )

    df = df_full.copy()
    df.index.name = "date"

    # Determine actual date range
    start_date = df.index.min()
    end_date   = df.index.max()
    n_obs      = len(df)

    print(f"  Final index: {start_date.date()} to {end_date.date()} ({n_obs} quarters)")

    print("\n[4/4] Checking for missing values in final dataset...")
    all_gaps: dict[str, list[str]] = {}
    for col in core_cols:
        gaps = check_missing(df[col], col)
        if gaps:
            all_gaps[col] = gaps

    if not all_gaps:
        print("  No missing values in any core column.")

    # Save output
    df.reset_index().to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved processed data -> {OUTPUT_CSV}")

    # ------------------------------------------------------------------
    # Write assumptions.md entry
    # ------------------------------------------------------------------
    assumption_entry = f"""
## [2026-06-21 / data-pipeline] Data acquisition assumptions

- [2026-06-21 / data-pipeline] Assumption: Inflation target = {INFLATION_TARGET}% applied to full series (1960-present). | Why: The Fed formally adopted 2% as its PCE inflation target in January 2012; the 2% figure was already the de-facto benchmark cited by Fed staff from the mid-1990s onward (Taylor 1993 used 2%). Applying it to the pre-1993 period is a modelling convenience that overstates the inflation gap during the 1970s–80s high-inflation era. Any model using inflation_gap pre-1993 should be interpreted with that in mind. | Alternative considered: piecewise target (e.g. 4% pre-1990, 3% 1990-1995, 2% post-1995) — deferred to modelling stage.

- [2026-06-21 / data-pipeline] Assumption: FEDFUNDS resampled to quarterly mean (not end-of-quarter spot). | Why: The monthly FEDFUNDS rate fluctuates within a quarter; the mean better represents the average policy stance during that quarter, consistent with the Taylor Rule literature. | Alternative considered: end-of-quarter value — would introduce within-quarter timing noise.

- [2026-06-21 / data-pipeline] Assumption: Inflation computed as 12-month % change in CPIAUCSL, then averaged to quarterly frequency. | Why: YoY change removes seasonal noise; averaging the three monthly YoY readings to a quarterly figure is smoother than picking one month. | Alternative considered: quarterly log-difference of CPI * 4 (annualised) — more volatile, not used.

- [2026-06-21 / data-pipeline] Assumption: CPIAUCSL fetch starts {FETCH_START} (one year before 1960-Q1) to allow the first 12-month difference to land in 1960-Q1. The warm-up rows are dropped before saving. | Why: YoY computation requires 12 prior monthly observations; without the extra year the series would begin in 1961. | Alternative considered: start in 1960, accept 1961 as first valid inflation obs.

- [2026-06-21 / data-pipeline] Assumption: Output gap = 100*(GDPC1-GDPPOT)/GDPPOT. Both series are CBO vintage-current at fetch time. GDPPOT is CBO's estimate; it is revised less frequently than GDPC1 and does not incorporate real-time data constraints. | Why: This is the standard textbook output gap used in Taylor (1993) and most subsequent empirical work. | Alternative considered: HP-filter trend of GDPC1 — introduces end-of-sample revision bias; deferred to robustness checks.

- [2026-06-21 / data-pipeline] Assumption: Series aligned on QE (quarter-end) convention. GDPC1 and GDPPOT native index converted to QE via resample().last(). | Why: Ensures a single consistent date key across monthly-resampled and native-quarterly series. | Alternative considered: QS (quarter-start) — no material difference; QE chosen to match common FRED download convention.
"""

    # Avoid duplicating if re-run
    existing = ASSUMPTIONS_FILE.read_text()
    if "2026-06-21 / data-pipeline" not in existing:
        append_assumption(assumption_entry)
        print(f"Appended assumptions -> {ASSUMPTIONS_FILE}")
    else:
        print(f"Assumptions already recorded in {ASSUMPTIONS_FILE}, skipping append.")

    # ------------------------------------------------------------------
    # Write data_summary.md
    # ------------------------------------------------------------------
    raw_ranges = {}
    for sid, s in raw.items():
        raw_ranges[sid] = (s.index.min().date(), s.index.max().date(), len(s))

    missing_section = ""
    if all_gaps:
        missing_section = "\n## Missing value warnings\n"
        for col, gaps in all_gaps.items():
            missing_section += f"- `{col}`: missing in quarters {', '.join(gaps)}\n"
    else:
        missing_section = "\n## Missing value warnings\n- None detected in any core column.\n"

    summary_text = f"""# Data Fetch Summary

Generated: {datetime.utcnow().isoformat()}Z
Script: `src/data_pipeline.py`
Method: `fredapi` (FRED_API_KEY environment variable)

## Raw series fetched

| FRED ID   | Description                                    | First obs      | Last obs       | N obs |
|-----------|------------------------------------------------|----------------|----------------|-------|
| FEDFUNDS  | Effective Federal Funds Rate (monthly)         | {raw_ranges['FEDFUNDS'][0]} | {raw_ranges['FEDFUNDS'][1]} | {raw_ranges['FEDFUNDS'][2]:,} |
| CPIAUCSL  | CPI All Urban Consumers (monthly)              | {raw_ranges['CPIAUCSL'][0]} | {raw_ranges['CPIAUCSL'][1]} | {raw_ranges['CPIAUCSL'][2]:,} |
| GDPC1     | Real GDP (quarterly, chained 2017 $)           | {raw_ranges['GDPC1'][0]} | {raw_ranges['GDPC1'][1]} | {raw_ranges['GDPC1'][2]:,} |
| GDPPOT    | Real Potential GDP, CBO (quarterly)            | {raw_ranges['GDPPOT'][0]} | {raw_ranges['GDPPOT'][1]} | {raw_ranges['GDPPOT'][2]:,} |

## Final processed dataset

- Output file: `data/processed/macro_data.csv`
- Columns: `date, ffr, inflation, inflation_gap, output_gap`
- Date range: **{start_date.date()} to {end_date.date()}**
- Number of observations: **{n_obs} quarters**
- Frequency: Quarterly (QE — quarter-end convention)

## Why the series starts on {start_date.date()}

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
{missing_section}
## Raw data files

Saved in `data/raw/`: {', '.join(f'`{sid}.csv`' for sid in FRED_SERIES)}
"""

    DATA_SUMMARY_FILE.write_text(summary_text)
    print(f"Saved data summary -> {DATA_SUMMARY_FILE}")

    # ------------------------------------------------------------------
    # Console summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Date range   : {start_date.date()} to {end_date.date()}")
    print(f"  Observations : {n_obs} quarters")
    print(f"  FRED series  : {', '.join(FRED_SERIES)}")
    print(f"  Data method  : fredapi (FRED_API_KEY env var)")
    print(f"  Output       : {OUTPUT_CSV}")
    if all_gaps:
        print(f"\n  MISSING DATA WARNING — see reports/assumptions.md")
        for col, gaps in all_gaps.items():
            print(f"    {col}: {gaps}")
    else:
        print("  Missing data : None detected")
    print()


if __name__ == "__main__":
    run()
