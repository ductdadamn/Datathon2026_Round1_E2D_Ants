"""
Step 2 — Generate Senior Median + DOW Baseline
===============================================
Builds a historical median seasonal baseline with day-of-week adjustment
factors and projects it onto the test period (2023-01-01 → 2024-07-01).

Output:
    precomputed/senior_baseline.csv   (548 rows: Date, Revenue, COGS)

This CSV is the seasonal component blended in Step 3.

NOTE: Pre-computed version is already in precomputed/. Only run this
      script if you need to regenerate from scratch.

Usage:
    python pipeline/step2_senior_baseline.py
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

THIS_DIR   = Path(__file__).resolve().parent
BACKUP_DIR = THIS_DIR.parent
OUT_DIR    = BACKUP_DIR / 'precomputed'
OUT_DIR.mkdir(exist_ok=True)

_local_data = BACKUP_DIR / 'data' / 'sales.csv'
_root_data  = BACKUP_DIR.parent / 'data' / 'sales.csv'
SALES_CSV   = _local_data if _local_data.exists() else _root_data

if not SALES_CSV.exists():
    print(f"ERROR: sales.csv not found. Copy it to BEST2_BACKUP/data/sales.csv")
    sys.exit(1)

print("Generating Senior Median + DOW Baseline...")

df = pd.read_csv(SALES_CSV, parse_dates=["Date"])

# Clip abnormal COGS (COGS > Revenue → replace with 0.92 × Revenue)
anomaly_mask = df['COGS'] > df['Revenue']
df.loc[anomaly_mask, 'COGS'] = 0.92 * df.loc[anomaly_mask, 'Revenue']

df['month'] = df['Date'].dt.month
df['day']   = df['Date'].dt.day
df['dow']   = df['Date'].dt.dayofweek

# Median (month, day) base values
base_stats = df.groupby(['month', 'day'])[['Revenue', 'COGS']].median().reset_index()
base_stats.rename(columns={'Revenue': 'BaseRevenue', 'COGS': 'BaseCOGS'}, inplace=True)
global_med_rev  = df['Revenue'].median()
global_med_cogs = df['COGS'].median()

df = df.merge(base_stats, on=['month', 'day'], how='left')
df['BaseRevenue'] = df['BaseRevenue'].fillna(global_med_rev)
df['BaseCOGS']    = df['BaseCOGS'].fillna(global_med_cogs)

# DOW adjustment factors (clipped to ±10%)
df['Rev_Ratio']  = df['Revenue'] / df['BaseRevenue']
df['COGS_Ratio'] = df['COGS']    / df['BaseCOGS']
factor_rev  = df.groupby('dow')['Rev_Ratio'].median().clip(0.90, 1.10).to_dict()
factor_cogs = df.groupby('dow')['COGS_Ratio'].median().clip(0.90, 1.10).to_dict()

# Project onto test period
test_dates = pd.date_range(start="2023-01-01", end="2024-07-01", freq="D")
test_df = pd.DataFrame({'Date': test_dates})
test_df['month'] = test_df['Date'].dt.month
test_df['day']   = test_df['Date'].dt.day
test_df['dow']   = test_df['Date'].dt.dayofweek

test_df = test_df.merge(base_stats, on=['month', 'day'], how='left')
test_df['BaseRevenue'] = test_df['BaseRevenue'].fillna(global_med_rev)
test_df['BaseCOGS']    = test_df['BaseCOGS'].fillna(global_med_cogs)
test_df['FactorRevenue'] = test_df['dow'].map(factor_rev)
test_df['FactorCOGS']    = test_df['dow'].map(factor_cogs)

out_path = OUT_DIR / 'senior_baseline.csv'
pd.DataFrame({
    'Date':    test_df['Date'].dt.strftime('%Y-%m-%d'),
    'Revenue': test_df['BaseRevenue'] * test_df['FactorRevenue'],
    'COGS':    test_df['BaseCOGS']    * test_df['FactorCOGS'],
}).to_csv(out_path, index=False)

print(f"Saved: {out_path}  ({len(test_df)} rows)")
print("Step 2 complete. Proceed to step3_blend.py")
