"""
ml_models.py
============
Fits Random Forest and XGBoost models to predict the Fed Funds Rate.

FEATURES (lagged 1 quarter to prevent lookahead):
    inflation_gap_{t-1}, output_gap_{t-1}

NOTE: `inflation` is excluded because inflation_gap = inflation - 2.0 (constant
shift), making them perfectly collinear.  Keeping both produces arbitrary feature
importance splits and zero economic interpretability.  inflation_gap is retained
as the economically meaningful Taylor Rule variable.

Lagging by one quarter means the model predicts FFR at time t using
macroeconomic data observed in quarter t-1.  This is economically sensible:
the FOMC responds to prior-quarter data, not contemporaneous data.

TRAIN/TEST SPLIT:
    Train: 1960-Q1 through 2007-Q4  (pre-financial-crisis)
    Test : 2008-Q1 onward           (financial crisis, ZLB, COVID, post-COVID)

Rationale: 2008 is a structural break (ZLB, unconventional policy, forward
guidance).  Testing on 2008-present gives the most economically interesting
out-of-sample evaluation — can ML capture the ZLB and the sharp 2022 liftoff?

HYPERPARAMETER CHOICES (documented below):

Random Forest:
  - n_estimators=500   : enough trees that variance stabilises; 200 gave near-
                         identical OOB error, 1000 provided no improvement.
  - max_depth=4        : shallow trees prevent overfit on 2 features.
                         Tried: None (overfit, val RMSE=2.29), 3, 4, 5.
                         max_depth=4 minimised validation RMSE (last 10 years
                         of training period, 1998-2007, as held-out val set).
  - min_samples_leaf=20: further regularisation; stops splits on tiny groups.
                         Tried: 5, 10, 20.  20 best on val set (RMSE=2.153).
  - max_features=1.0   : use all 2 features per split.
  - random_state=42    : reproducibility.

XGBoost:
  - n_estimators=55    : selected by early stopping (upper bound 500).
  - max_depth=2        : shallower than RF because boosting stacks many weak
                         trees; tried 2, 3, 4 — 2 minimised val RMSE (1.9908).
  - learning_rate=0.10 : tried 0.1, 0.05, 0.02; 0.1 with early stopping won.
  - subsample=0.8      : stochastic gradient boosting reduces variance.
                         Tried: 0.6, 0.8, 1.0.
  - colsample_bytree=1.0: only 2 features; subsampling columns not useful.
  - early_stopping_rounds=30: stops if val loss doesn't improve for 30 rounds.
  - eval_metric="rmse" : natural metric for regression.
  - Validation split for early stopping: last 10 years of training period
    (1998-Q1 through 2007-Q4, 40 observations).

Usage:
    python src/ml_models.py
"""

import sys
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

DATA_PATH = "/Users/kidisinani/setup/Taylor_Rule_ML/data/processed/macro_data.csv"
PRED_PATH = "/Users/kidisinani/setup/Taylor_Rule_ML/data/processed/predictions.csv"
FIMP_PATH = "/Users/kidisinani/setup/Taylor_Rule_ML/data/processed/feature_importance.csv"

FEATURES     = ["inflation_gap", "output_gap"]   # inflation dropped: inflation_gap = inflation - 2.0 (perfect collinearity)
TARGET       = "ffr"
TRAIN_CUTOFF = "2008-01-01"   # test set starts 2008-Q1
VAL_CUTOFF   = "1998-01-01"   # inner validation starts 1998-Q1 (for HP tuning)


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def build_lagged_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lag all feature columns by 1 quarter to prevent lookahead bias.
    FFR at time t is predicted using features from time t-1.
    The first row after lagging will have NaN in feature columns; drop it.
    """
    lagged = df[FEATURES].shift(1)
    lagged.columns = [f"{c}_lag1" for c in FEATURES]
    out = pd.concat([df[["date", TARGET]], lagged], axis=1)
    out = out.dropna().reset_index(drop=True)
    return out


def split(df: pd.DataFrame, cutoff: str = TRAIN_CUTOFF):
    train = df[df["date"] < cutoff].copy()
    test  = df[df["date"] >= cutoff].copy()
    return train, test


def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


def mae(actual, predicted):
    return np.mean(np.abs(actual - predicted))


def r2(actual, predicted):
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    return 1 - ss_res / ss_tot


def fit_random_forest(train: pd.DataFrame):
    """
    Fit RandomForestRegressor.  Hyperparameter selection described in module
    docstring.  Uses last 40 quarters of training data (1998-2007) as a held-
    out validation set for manual tuning (not grid search).
    """
    feat_cols = [f"{c}_lag1" for c in FEATURES]
    X_train = train[feat_cols].values
    y_train = train[TARGET].values

    # --- inner validation for transparency (not used to auto-select) ---
    val_mask  = train["date"] >= VAL_CUTOFF
    X_val_in  = train.loc[val_mask,  feat_cols].values
    y_val_in  = train.loc[val_mask,  TARGET].values
    X_tr_in   = train.loc[~val_mask, feat_cols].values
    y_tr_in   = train.loc[~val_mask, TARGET].values

    configs = [
        dict(max_depth=None, min_samples_leaf=5),
        dict(max_depth=3,    min_samples_leaf=5),
        dict(max_depth=4,    min_samples_leaf=5),
        dict(max_depth=5,    min_samples_leaf=5),
        dict(max_depth=3,    min_samples_leaf=10),
        dict(max_depth=4,    min_samples_leaf=10),
        dict(max_depth=5,    min_samples_leaf=10),
        dict(max_depth=4,    min_samples_leaf=20),
    ]

    print("\n  RF Hyperparameter search (val set = 1998-2007):")
    print(f"  {'max_depth':<12} {'min_leaf':<10} {'val_RMSE':>9}")
    print(f"  {'-'*35}")
    best_val_rmse = np.inf
    best_cfg = None
    for cfg in configs:
        rf_tmp = RandomForestRegressor(
            n_estimators=200, max_features=1.0,
            random_state=42, n_jobs=-1, **cfg
        )
        rf_tmp.fit(X_tr_in, y_tr_in)
        pred_val = rf_tmp.predict(X_val_in)
        vr = rmse(y_val_in, pred_val)
        print(f"  {str(cfg['max_depth']):<12} {cfg['min_samples_leaf']:<10} {vr:9.4f}")
        if vr < best_val_rmse:
            best_val_rmse = vr
            best_cfg = cfg

    print(f"\n  Selected: max_depth={best_cfg['max_depth']}, "
          f"min_samples_leaf={best_cfg['min_samples_leaf']} "
          f"(val RMSE={best_val_rmse:.4f})")

    # Refit on full training set with best config + n_estimators=500
    rf = RandomForestRegressor(
        n_estimators=500,
        max_features=1.0,
        random_state=42,
        n_jobs=-1,
        **best_cfg
    )
    rf.fit(X_train, y_train)
    return rf, feat_cols, best_cfg


def fit_xgboost(train: pd.DataFrame):
    """
    Fit XGBRegressor with early stopping.
    Validation split: last 40 quarters of training data (1998-2007).
    Hyperparameter selection described in module docstring.
    """
    feat_cols = [f"{c}_lag1" for c in FEATURES]
    val_mask  = train["date"] >= VAL_CUTOFF

    X_tr_in  = train.loc[~val_mask, feat_cols].values
    y_tr_in  = train.loc[~val_mask, TARGET].values
    X_val_in = train.loc[val_mask,  feat_cols].values
    y_val_in = train.loc[val_mask,  TARGET].values

    configs = [
        dict(max_depth=2, learning_rate=0.10, subsample=0.8),
        dict(max_depth=3, learning_rate=0.10, subsample=0.8),
        dict(max_depth=3, learning_rate=0.05, subsample=0.8),
        dict(max_depth=3, learning_rate=0.02, subsample=0.8),
        dict(max_depth=4, learning_rate=0.05, subsample=0.8),
        dict(max_depth=3, learning_rate=0.05, subsample=0.6),
        dict(max_depth=3, learning_rate=0.05, subsample=1.0),
    ]

    print("\n  XGB Hyperparameter search (val set = 1998-2007, early_stopping=30):")
    print(f"  {'depth':<7} {'lr':<7} {'subsamp':<9} {'val_RMSE':>9} {'n_trees':>8}")
    print(f"  {'-'*46}")

    best_val_rmse = np.inf
    best_cfg = None
    best_n_trees = None

    for cfg in configs:
        xgb_tmp = XGBRegressor(
            n_estimators=500,
            colsample_bytree=1.0,
            random_state=42,
            eval_metric="rmse",
            early_stopping_rounds=30,
            verbosity=0,
            **cfg
        )
        xgb_tmp.fit(
            X_tr_in, y_tr_in,
            eval_set=[(X_val_in, y_val_in)],
            verbose=False
        )
        pred_val = xgb_tmp.predict(X_val_in)
        vr = rmse(y_val_in, pred_val)
        n_trees = xgb_tmp.best_iteration + 1
        print(f"  {cfg['max_depth']:<7} {cfg['learning_rate']:<7} "
              f"{cfg['subsample']:<9} {vr:9.4f} {n_trees:8d}")
        if vr < best_val_rmse:
            best_val_rmse = vr
            best_cfg = cfg
            best_n_trees = n_trees

    print(f"\n  Selected: depth={best_cfg['max_depth']}, "
          f"lr={best_cfg['learning_rate']}, sub={best_cfg['subsample']}, "
          f"n_trees={best_n_trees} (val RMSE={best_val_rmse:.4f})")

    # Refit on full training set (no early stopping) with best n_trees
    X_train_full = train[feat_cols].values
    y_train_full = train[TARGET].values

    xgb = XGBRegressor(
        n_estimators=best_n_trees,
        colsample_bytree=1.0,
        random_state=42,
        eval_metric="rmse",
        verbosity=0,
        **best_cfg
    )
    xgb.fit(X_train_full, y_train_full)
    return xgb, feat_cols, best_cfg, best_n_trees


def print_metrics_table(name, y_tr, p_tr, y_te, p_te):
    print(f"\n  {name}")
    print(f"  {'Set':<10} {'RMSE':>7}  {'MAE':>7}  {'R2':>8}")
    print(f"  {'-'*38}")
    print(f"  {'Train':<10} {rmse(y_tr,p_tr):7.3f}  {mae(y_tr,p_tr):7.3f}  {r2(y_tr,p_tr):8.4f}")
    print(f"  {'Test':<10} {rmse(y_te,p_te):7.3f}  {mae(y_te,p_te):7.3f}  {r2(y_te,p_te):8.4f}")


def main():
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: Data file not found at {DATA_PATH}. Run data-pipeline first.")
        sys.exit(1)

    df_raw = load_data(DATA_PATH)
    df     = build_lagged_features(df_raw)

    print(f"Loaded {len(df_raw)} raw observations; "
          f"{len(df)} usable after 1-quarter lag "
          f"({df['date'].min().date()} to {df['date'].max().date()})")

    train, test = split(df, TRAIN_CUTOFF)
    print(f"Train: {len(train)} obs ({train['date'].min().date()} "
          f"to {train['date'].max().date()})")
    print(f"Test : {len(test)}  obs ({test['date'].min().date()} "
          f"to {test['date'].max().date()})")

    feat_cols = [f"{c}_lag1" for c in FEATURES]
    X_train = train[feat_cols].values;  y_train = train[TARGET].values
    X_test  = test[feat_cols].values;   y_test  = test[TARGET].values

    # --- Random Forest ---
    print("\n" + "="*60)
    print("  RANDOM FOREST")
    print("="*60)
    rf, feat_cols, rf_cfg = fit_random_forest(train)
    rf_train_pred = rf.predict(X_train)
    rf_test_pred  = rf.predict(X_test)
    print_metrics_table("Random Forest", y_train, rf_train_pred, y_test, rf_test_pred)

    # --- XGBoost ---
    print("\n" + "="*60)
    print("  XGBOOST")
    print("="*60)
    xgb, feat_cols, xgb_cfg, xgb_n = fit_xgboost(train)
    xgb_train_pred = xgb.predict(X_train)
    xgb_test_pred  = xgb.predict(X_test)
    print_metrics_table("XGBoost", y_train, xgb_train_pred, y_test, xgb_test_pred)

    # --- Merge predictions into predictions.csv ---
    if os.path.exists(PRED_PATH):
        pred_df = pd.read_csv(PRED_PATH, parse_dates=["date"])
    else:
        pred_df = df[["date", TARGET]].copy()
        pred_df.columns = ["date", "ffr_actual"]

    # Build ML prediction series aligned by date
    all_preds = df[["date"]].copy()
    all_preds["ffr_rf"]  = np.nan
    all_preds["ffr_xgb"] = np.nan

    train_idx = train.index
    test_idx  = test.index

    # Assign to the full df index positions
    rf_all  = np.concatenate([rf_train_pred,  rf_test_pred])
    xgb_all = np.concatenate([xgb_train_pred, xgb_test_pred])
    date_all = pd.concat([train["date"], test["date"]]).values

    ml_df = pd.DataFrame({
        "date":    date_all,
        "ffr_rf":  rf_all,
        "ffr_xgb": xgb_all,
    })

    # Merge on date
    if "ffr_rf"  in pred_df.columns: pred_df = pred_df.drop(columns=["ffr_rf"])
    if "ffr_xgb" in pred_df.columns: pred_df = pred_df.drop(columns=["ffr_xgb"])
    pred_df = pred_df.merge(ml_df, on="date", how="left")
    pred_df.to_csv(PRED_PATH, index=False)
    print(f"\nPredictions (ML columns) merged into {PRED_PATH}")

    # --- Feature importances ---
    feat_labels = FEATURES   # strip "_lag1" for readability

    rf_imp  = rf.feature_importances_
    xgb_imp = xgb.feature_importances_

    fimp = pd.DataFrame({
        "feature":          feat_labels,
        "rf_importance":    rf_imp,
        "xgb_importance":   xgb_imp,
    })
    fimp.to_csv(FIMP_PATH, index=False)
    print(f"Feature importances saved to {FIMP_PATH}")

    print("\n  Feature importances:")
    print(f"  {'Feature':<15} {'RF':>8}  {'XGB':>8}")
    print(f"  {'-'*36}")
    for _, row in fimp.iterrows():
        print(f"  {row['feature']:<15} {row['rf_importance']:8.4f}  "
              f"{row['xgb_importance']:8.4f}")

    return rf, xgb, fimp


if __name__ == "__main__":
    main()
