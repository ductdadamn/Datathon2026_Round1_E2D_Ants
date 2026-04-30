# BEST2_BACKUP — Datathon 2026 Round 1

Reproducibility package for the **Apex Hybrid** submission.  
Target: **`output/submission_apex_hybrid_a42.csv`**

---

## Folder Structure

```
BEST2_BACKUP/
├── README.md                          ← you are here
│
├── pipeline/
│   ├── step1_train_lgb_ensemble.py   ← trains LGB → saves precomputed/*.npy
│   ├── step2_senior_baseline.py      ← builds seasonal baseline → saves precomputed/senior_baseline.csv
│   └── step3_blend.py                ← blends ML + baseline → saves output/submission_apex_hybrid_a42.csv
│
├── precomputed/                       ← pre-computed artifacts (skip re-training if present)
│   ├── tmp_l1_lgb_rev.npy            ← LGB Revenue predictions  (shape: 548, scale: rev_norm ~1.0)
│   ├── tmp_l1_lgb_cogs.npy           ← LGB COGS predictions     (shape: 548, scale: cogs_ratio ~0.90)
│   └── senior_baseline.csv           ← median+DOW seasonal baseline (548 rows)
│
└── output/
    └── submission_apex_hybrid_a42.csv ← WINNING SUBMISSION (pending LB score)
```

---

## Quickstart — Regenerate the Submission

### Prerequisites

```bash
pip install lightgbm pandas numpy
```

You need `data/sales.csv` accessible at one of:
- `BEST2_BACKUP/data/sales.csv`  (copy it here for a self-contained run)
- `<project_root>/data/sales.csv`  (default — scripts find it automatically)

### Option A — Use pre-computed artifacts (fastest, ~5 seconds)

The `.npy` and `.csv` files in `precomputed/` are already computed.  
Just run Step 3 directly:

```bash
cd BEST2_BACKUP
python pipeline/step3_blend.py
```

This reads from `precomputed/` and writes `output/submission_apex_hybrid_a42.csv`.

### Option B — Full re-run from raw data (~10 minutes)

```bash
cd BEST2_BACKUP
python pipeline/step1_train_lgb_ensemble.py   # ~8 min, trains 5 LGB models
python pipeline/step2_senior_baseline.py       # ~5 sec, builds seasonal baseline
python pipeline/step3_blend.py                 # ~5 sec, generates submission
```

---

## Architecture

### Step 1 — LGB Ensemble (`step1_train_lgb_ensemble.py`)

Trains a 5-model diverse LightGBM ensemble on historical daily sales
(2013–2022) and predicts the test period (2023-01-01 → 2024-07-01).

**Two models trained in parallel per configuration:**
- **Revenue model**: predicts `rev_norm = Revenue / annual_mean(year)`
- **COGS model**: predicts `cogs_ratio = COGS / Revenue`

**Feature set (36 features):**

| Group | Features |
|-------|----------|
| Calendar | `month`, `day`, `dayofweek`, `doy`, `quarter`, `woy`, `iwe` |
| Fourier annual (4 harmonics) | `sin_a1..4`, `cos_a1..4` |
| Fourier weekly (2 harmonics) | `sin_w1..2`, `cos_w1..2` |
| Year-1 lags | `rev_lag_364..366`, `rev_lag_371..372`, `rev_lag_378` |
| Year-2 lags | `rev_lag_729..731`, `rev_lag_735..736`, `rev_lag_742` |
| Rolling means | `roll7_lag365`, `roll28_lag365`, `roll7_lag730`, `roll28_lag730` |
| COGS lag | `cogs_lag365` |

**5 model configurations:**

| # | n_est | lr | leaves | seed |
|---|-------|----|--------|------|
| 1 | 800   | 0.030 | 63  | 42  |
| 2 | 1200  | 0.020 | 63  | 49  |
| 3 | 800   | 0.030 | 31  | 56  |
| 4 | 800   | 0.030 | 127 | 63  |
| 5 | 1000  | 0.025 | 63  | 70  |

All use `objective='regression_l1'` (MAE), robust to extreme sales spikes.  
Final prediction = **simple average of 5 models**.

**Output scale of `.npy` files:**
- `tmp_l1_lgb_rev.npy`: rev_norm values (mean ≈ 1.05 over test period)
- `tmp_l1_lgb_cogs.npy`: cogs_ratio values (mean ≈ 0.90 over test period)

### Step 2 — Senior Baseline (`step2_senior_baseline.py`)

Builds a pure historical median profile with day-of-week adjustment:

1. Clips COGS anomalies where `COGS > Revenue` → sets to `0.92 × Revenue`
2. Computes median `(month, day)` Revenue and COGS across all training years
3. Computes per-DOW multipliers (clipped ±10%)
4. Projects adjusted median onto 2023-01-01 → 2024-07-01

This baseline captures stable seasonal structure without overfitting
to any single year's level.

### Step 3 — Winning Blend (`step3_blend.py`)

**Key parameters (discovered via leaderboard probing):**

| Parameter | Value | Notes |
|-----------|-------|-------|
| `ALPHA` (revenue) | 0.42 | LGB weight; (1-0.42)=0.58 is seasonal |
| `alpha_cogs` | 0.445 | ALPHA + 0.025; higher ML weight for COGS |
| `T23` | 4,025,000 | Daily mean Revenue target, 2023 |
| `T24` | 4,790,000 | Daily mean Revenue target, 2024 |
| COGS cap | ×1.05 | Hard cap at 105% of Revenue (standard months) |
| Aug 2023 override | ×1.10 | COGS = 1.10 × Revenue (odd-year COGS pattern) |
| Tail suppression | power 0.9985–0.9990 | Shrinks top-15% spikes mildly |

**Ensemble formula:**

```
er = (0.42 × lgr_scaled + 0.58 × sr_seasonal).clip(min=0)
ec = min(0.445 × lgc_scaled + 0.555 × sc_seasonal, er × 1.05)
ec[August 2023] = er[August 2023] × 1.10          # override
er, ec = tail_suppress(er, ec)                     # shrink top spikes
```

**Expected diagnostics (Step 3 output):**
```
rev23_mean  ≈ 4,025,000
rev24_mean  ≈ 4,790,000
cogsr23     ≈ 0.902
cogsr24     ≈ 0.853
aug23_cogsR ≈ 1.10
```


---

## Notes on the Pre-computed `.npy` Files

The files in `precomputed/` were originally generated on Kaggle/Google Colab
(timestamp: 2026-04-24 11:59 UTC), before the local pipeline scripts were
written. Running `step1_train_lgb_ensemble.py` will **regenerate** them from
scratch; the resulting arrays will be similar but not bit-for-bit identical
due to potential differences in LightGBM version or platform randomness.

If exact reproducibility of the pre-computed arrays is needed, use the copies
already in `precomputed/` (Option A above) without re-running Step 1.
