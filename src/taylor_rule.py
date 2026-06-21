"""
taylor_rule.py
==============
Fits two versions of the Taylor Rule to the macro dataset:

1. CALIBRATED (Taylor 1993)
   FFR = r_star + pi + 0.5*(pi - pi_star) + 0.5*y
   with r_star=2, pi_star=2 hardcoded — purely mechanical, no estimation.

2. UNRESTRICTED OLS
   FFR = beta0 + beta1*inflation_gap + beta2*output_gap + eps
   Coefficients estimated via statsmodels OLS on TRAINING DATA ONLY (pre-2008).
   Predictions are generated for the full sample for out-of-sample evaluation.
   Note: inflation excluded — inflation_gap = inflation - 2.0 (perfect collinearity).

Assumptions documented in reports/assumptions.md.

Usage:
    python src/taylor_rule.py
"""

import sys
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_PATH    = "/Users/kidisinani/setup/Taylor_Rule_ML/data/processed/macro_data.csv"
OUT_PATH     = "/Users/kidisinani/setup/Taylor_Rule_ML/data/processed/predictions.csv"
TRAIN_CUTOFF = "2008-01-01"   # OLS estimated on pre-2008 data only

# --- Taylor (1993) calibration constants ---
R_STAR   = 2.0   # equilibrium real rate (%)
PI_STAR  = 2.0   # inflation target (%)
THETA    = 0.5   # Taylor (1993) weight on inflation gap
PHI      = 0.5   # Taylor (1993) weight on output gap


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def calibrated_taylor(df: pd.DataFrame) -> pd.Series:
    """
    Hard-coded Taylor (1993) rule:
        FFR = r* + pi + theta*(pi - pi*) + phi*y
            = 2 + pi + 0.5*(pi - 2) + 0.5*y
    Equivalent to: 1 + 1.5*pi + 0.5*y
    No estimation — purely from the 1993 paper.
    """
    pi = df["inflation"]
    y  = df["output_gap"]
    pred = R_STAR + pi + THETA * (pi - PI_STAR) + PHI * y
    return pred


def unrestricted_ols(df: pd.DataFrame):
    """
    OLS regression:
        FFR = b0 + b1*inflation_gap + b2*output_gap + eps

    COLLINEARITY NOTE:
    inflation_gap = inflation - pi* = inflation - 2.0 (constant).
    Therefore inflation and inflation_gap are perfectly collinear (corr=1.0).
    Including both would make the design matrix rank-deficient, so we use
    inflation_gap alone.  This is econometrically equivalent to:
        FFR = (b0 + b1*pi*) + b1*inflation + b2*output_gap
    where:
      - b0 is the intercept (should equal r* + pi* = 4.0 if Taylor holds)
      - b1 is the coefficient on inflation_gap
           (should equal 1+theta = 1.5 in the Taylor parameterisation, where
            the data-consistent coefficient on (pi - pi*) is (1+theta) because
            Taylor writes r* + pi + theta*(pi-pi*) = r* + (1+theta)*pi - theta*pi*)
      - b2 is the coefficient on output_gap (should equal phi = 0.5)

    Using inflation_gap directly means b0 absorbs (r* + (1+theta)*pi*) = 4.0
    in the Taylor calibration.
    """
    y  = df["ffr"]
    X  = sm.add_constant(df[["inflation_gap", "output_gap"]])
    model  = sm.OLS(y, X).fit(cov_type="HC3")   # HC3 robust SE for heteroskedasticity
    return model


def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


def mae(actual, predicted):
    return np.mean(np.abs(actual - predicted))


def r2(actual, predicted):
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    return 1 - ss_res / ss_tot


def print_ols_summary(model, title: str = "OLS"):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(model.summary())


def fit_and_save(df: pd.DataFrame):
    """
    Fits both OLS specifications, computes metrics, returns predictions DataFrame.
    Unrestricted OLS is estimated on training data only (pre-TRAIN_CUTOFF);
    predictions are then generated for the full sample to enable out-of-sample
    evaluation on the test period without any data leakage.
    """
    # --- 1. Calibrated Taylor (1993) — no estimation, applies to full sample ---
    df["ffr_ols_taylor"] = calibrated_taylor(df)

    # --- 2. Unrestricted OLS — fit on TRAIN only, predict on full sample ---
    df_train = df[df["date"] < TRAIN_CUTOFF]
    ols_model = unrestricted_ols(df_train)
    X_full = sm.add_constant(df[["inflation_gap", "output_gap"]])
    df["ffr_ols_unrestricted"] = ols_model.predict(X_full)

    return df, ols_model


def report_metrics(df: pd.DataFrame, ols_model):
    """Print train/test metrics for the two OLS specifications."""

    # Train/test split consistent with ML models: train <2008, test >=2008
    train_mask = df["date"] < "2008-01-01"
    test_mask  = ~train_mask

    print("\n" + "="*60)
    print("  OLS TAYLOR RULE — METRICS")
    print("="*60)

    for label, mask in [("FULL SAMPLE", pd.Series(True, index=df.index)),
                        ("TRAIN (<2008)", train_mask),
                        ("TEST (>=2008)", test_mask)]:
        sub = df[mask]
        actual = sub["ffr"]

        print(f"\n  {label}  (n={mask.sum()})")
        print(f"  {'Model':<22}  {'RMSE':>6}  {'MAE':>6}  {'R2':>7}")
        print(f"  {'-'*48}")
        for col, name in [("ffr_ols_taylor",       "Calibrated Taylor"),
                          ("ffr_ols_unrestricted",  "Unrestricted OLS")]:
            p = sub[col]
            print(f"  {name:<22}  {rmse(actual,p):6.3f}  {mae(actual,p):6.3f}  {r2(actual,p):7.4f}")

    print("\n--- Unrestricted OLS Coefficients ---")
    print(f"  Intercept    : {ols_model.params['const']:.4f}  "
          f"(Taylor calibration: r*+(1+theta)*pi* = {R_STAR+(1+THETA)*PI_STAR:.1f})")
    print(f"  inflation_gap: {ols_model.params['inflation_gap']:.4f}  "
          f"(Taylor calibration: 1+theta = {1+THETA:.1f})")
    print(f"  output_gap   : {ols_model.params['output_gap']:.4f}  "
          f"(Taylor calibration: phi = {PHI:.1f})")
    print(f"  R-squared    : {ols_model.rsquared:.4f}")
    print(f"  Adj. R2      : {ols_model.rsquared_adj:.4f}")
    print(f"  Obs (train)  : {int(ols_model.nobs)}  [fit on pre-{TRAIN_CUTOFF} only]")


def main():
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: Data file not found at {DATA_PATH}. Run data-pipeline first.")
        sys.exit(1)

    df = load_data(DATA_PATH)
    print(f"Loaded {len(df)} observations from {df['date'].min().date()} "
          f"to {df['date'].max().date()}")

    df, ols_model = fit_and_save(df)

    print_ols_summary(ols_model, "Unrestricted OLS — Full Summary")
    report_metrics(df, ols_model)

    # Save predictions (ML columns will be filled in by ml_models.py)
    out_cols = ["date", "ffr", "ffr_ols_taylor", "ffr_ols_unrestricted"]
    out_df = df[out_cols].copy()
    out_df.columns = ["date", "ffr_actual", "ffr_ols_taylor", "ffr_ols_unrestricted"]
    out_df.to_csv(OUT_PATH, index=False)
    print(f"\nPredictions (OLS columns) saved to {OUT_PATH}")

    return df, ols_model


if __name__ == "__main__":
    main()
