"""
Step 1 — Train 5-Model Diverse LGB Ensemble
============================================
Trains a 5-configuration LightGBM ensemble on historical sales data
(2013-01-01 → 2022-12-31) and saves two prediction arrays for the
test period (2023-01-01 → 2024-07-01, 548 days):

  precomputed/tmp_l1_lgb_rev.npy   — rev_norm predictions  (shape: 548,)
  precomputed/tmp_l1_lgb_cogs.npy  — cogs_ratio predictions (shape: 548,)

These arrays are the input to Step 3 (blend).

NOTE: Pre-computed versions are already in precomputed/. Only run this
      script if you need to retrain from scratch (e.g. with new data).

Usage:
    python pipeline/step1_train_lgb_ensemble.py
    # or from project root:
    python BEST2_BACKUP/pipeline/step1_train_lgb_ensemble.py

Data requirement:
    Expects data/sales.csv in the project root (../../data/sales.csv
    relative to this file) or in BEST2_BACKUP/data/sales.csv.
"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# ── Path resolution ───────────────────────────────────────────────────────────
THIS_DIR   = Path(__file__).resolve().parent          # .../BEST2_BACKUP/pipeline/
BACKUP_DIR = THIS_DIR.parent                          # .../BEST2_BACKUP/
OUT_DIR    = BACKUP_DIR / 'precomputed'
OUT_DIR.mkdir(exist_ok=True)

# Look for data in BEST2_BACKUP/data/ first, then project root data/
_local_data = BACKUP_DIR / 'data' / 'sales.csv'
_root_data  = BACKUP_DIR.parent / 'data' / 'sales.csv'
SALES_CSV   = _local_data if _local_data.exists() else _root_data

if not SALES_CSV.exists():
    print(f"ERROR: sales.csv not found at {_local_data} or {_root_data}")
    print("       Copy data/sales.csv into BEST2_BACKUP/data/ or ensure project root data/ exists.")
    sys.exit(1)

print(f"Using sales data: {SALES_CSV}")

SEED       = 42
TRAIN_END  = pd.Timestamp('2022-12-31')
TEST_START = pd.Timestamp('2023-01-01')
TEST_END   = pd.Timestamp('2024-07-01')
np.random.seed(SEED)

# ── Load and prepare data ─────────────────────────────────────────────────────
sales = pd.read_csv(SALES_CSV, parse_dates=['Date'])
sales = sales.sort_values('Date').reset_index(drop=True)
print(f"Loaded {len(sales):,} rows | {sales['Date'].min().date()} → {sales['Date'].max().date()}")

# Build a full date spine (training + test) so lag features carry through
spine = pd.DataFrame({'Date': pd.date_range(sales['Date'].min(), TEST_END, freq='D')})
df = spine.merge(sales[['Date', 'Revenue', 'COGS']], on='Date', how='left')

# Derived targets
df['cogs_ratio'] = (df['COGS'] / df['Revenue']).astype(float)

# Annual normalization — rev_norm is the ML target for Revenue
annual_mean = (
    sales[sales['Date'] <= TRAIN_END]
    .assign(year=lambda x: x['Date'].dt.year)
    .groupby('year')['Revenue'].mean()
)
df['year'] = df['Date'].dt.year
df['rev_norm'] = df['Revenue'] / df['year'].map(annual_mean)

# ── Feature engineering ───────────────────────────────────────────────────────
d = df['Date']
df['month']      = d.dt.month
df['day']        = d.dt.day
df['dayofweek']  = d.dt.dayofweek
df['doy']        = d.dt.dayofyear
df['quarter']    = d.dt.quarter
df['woy']        = d.dt.isocalendar().week.astype(int)
df['iwe']        = (d.dt.dayofweek >= 5).astype(int)   # is weekend

doy = d.dt.dayofyear.values.astype(float)
dow = d.dt.dayofweek.values.astype(float)
for k in range(1, 5):
    df[f'sin_a{k}'] = np.sin(2 * np.pi * k * doy / 365.25)
    df[f'cos_a{k}'] = np.cos(2 * np.pi * k * doy / 365.25)
for k in range(1, 3):
    df[f'sin_w{k}'] = np.sin(2 * np.pi * k * dow / 7.0)
    df[f'cos_w{k}'] = np.cos(2 * np.pi * k * dow / 7.0)

# Year-over-year lag features (look back 1 and 2 years, ±1 week window)
for lag_days in [364, 365, 366, 371, 372, 378]:
    df[f'rev_lag_{lag_days}'] = df['rev_norm'].shift(lag_days)
for lag_days in [729, 730, 731, 735, 736, 742]:
    df[f'rev_lag_{lag_days}'] = df['rev_norm'].shift(lag_days)

# Rolling means at 1-year and 2-year lags
df['roll7_lag365']  = df['rev_norm'].shift(365).rolling(7,  min_periods=1).mean()
df['roll28_lag365'] = df['rev_norm'].shift(358).rolling(28, min_periods=1).mean()
df['roll7_lag730']  = df['rev_norm'].shift(730).rolling(7,  min_periods=1).mean()
df['roll28_lag730'] = df['rev_norm'].shift(723).rolling(28, min_periods=1).mean()
df['cogs_lag365']   = df['cogs_ratio'].shift(365)

FEATS = [
    'month', 'day', 'dayofweek', 'doy', 'quarter', 'woy', 'iwe',
    'sin_a1', 'cos_a1', 'sin_a2', 'cos_a2', 'sin_a3', 'cos_a3', 'sin_a4', 'cos_a4',
    'sin_w1', 'cos_w1', 'sin_w2', 'cos_w2',
    'rev_lag_364', 'rev_lag_365', 'rev_lag_366',
    'rev_lag_371', 'rev_lag_372', 'rev_lag_378',
    'rev_lag_729', 'rev_lag_730', 'rev_lag_731',
    'rev_lag_735', 'rev_lag_736', 'rev_lag_742',
    'roll7_lag365', 'roll28_lag365', 'roll7_lag730', 'roll28_lag730',
    'cogs_lag365',
]

train_df = df[df['Date'] <= TRAIN_END].dropna(subset=['rev_norm', 'cogs_ratio'] + FEATS)
test_df  = df[df['Date'] >= TEST_START]

print(f"Train rows: {len(train_df):,}  |  Test rows: {len(test_df):,}  |  Features: {len(FEATS)}")

# ── 5-model diverse LGB ensemble ─────────────────────────────────────────────
# Each model uses a different random seed and hyperparameter configuration.
# L1 (MAE) objective is used throughout — robust to the extreme sales spikes.
CONFIGS = [
    dict(n_estimators=800,  learning_rate=0.030, num_leaves=63,  min_child_samples=10,
         subsample=0.8,  colsample_bytree=0.8,  reg_alpha=0.1, reg_lambda=0.1),
    dict(n_estimators=1200, learning_rate=0.020, num_leaves=63,  min_child_samples=10,
         subsample=0.8,  colsample_bytree=0.8,  reg_alpha=0.1, reg_lambda=0.1),
    dict(n_estimators=800,  learning_rate=0.030, num_leaves=31,  min_child_samples=20,
         subsample=0.8,  colsample_bytree=0.8,  reg_alpha=0.1, reg_lambda=0.2),
    dict(n_estimators=800,  learning_rate=0.030, num_leaves=127, min_child_samples=5,
         subsample=0.7,  colsample_bytree=0.7,  reg_alpha=0.2, reg_lambda=0.1),
    dict(n_estimators=1000, learning_rate=0.025, num_leaves=63,  min_child_samples=15,
         subsample=0.9,  colsample_bytree=0.9,  reg_alpha=0.05, reg_lambda=0.05),
]

rev_preds  = []
cogs_preds = []
X_train = train_df[FEATS]
X_test  = test_df[FEATS]

for i, cfg in enumerate(CONFIGS):
    seed_i = SEED + i * 7
    print(f"  Training model {i+1}/5 (seed={seed_i}, leaves={cfg['num_leaves']}, "
          f"n_est={cfg['n_estimators']}) ...", end=' ', flush=True)

    rm = lgb.LGBMRegressor(objective='regression_l1', verbose=-1, n_jobs=-1,
                            random_state=seed_i, **cfg)
    rm.fit(X_train, train_df['rev_norm'])
    rp = rm.predict(X_test)
    rev_preds.append(rp)

    cr = lgb.LGBMRegressor(objective='regression_l1', verbose=-1, n_jobs=-1,
                            random_state=seed_i, **cfg)
    cr.fit(X_train, train_df['cogs_ratio'])
    cp = cr.predict(X_test).clip(0.05, 1.50)
    cogs_preds.append(cp)

    print(f"rev_norm_mean={rp.mean():.4f}  cogs_ratio_mean={cp.mean():.4f}")

# Ensemble average
div_rev  = np.mean(rev_preds,  axis=0)
div_cogs = np.mean(cogs_preds, axis=0)
print(f"\nEnsemble: rev_norm_mean={div_rev.mean():.4f}  cogs_ratio_mean={div_cogs.mean():.4f}")
print(f"  rev  range: [{div_rev.min():.4f}, {div_rev.max():.4f}]")
print(f"  cogs range: [{div_cogs.min():.4f}, {div_cogs.max():.4f}]")

# ── Save ──────────────────────────────────────────────────────────────────────
rev_path  = OUT_DIR / 'tmp_l1_lgb_rev.npy'
cogs_path = OUT_DIR / 'tmp_l1_lgb_cogs.npy'
np.save(rev_path,  div_rev)
np.save(cogs_path, div_cogs)
print(f"\nSaved: {rev_path}")
print(f"Saved: {cogs_path}")
print("\nStep 1 complete. Proceed to step2_senior_baseline.py")
