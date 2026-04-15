# Census Income Classification and Customer Segmentation

**Candidate:** Basanth Periyapatna Roopa Kumar

## What this produces

Running the three scripts in order generates:

- **39 figures** saved to `outputs/figures/` — EDA charts, PR/ROC curves, SHAP plots, segment visualizations
- **10 model files** saved to `outputs/models/` — three trained classifiers, two segmentation models, metrics CSV, fairness CSV, segment profile CSVs
- **Key printed results** matching what the report cites:
  - LightGBM PR-AUC: **0.6823** on 1995 held-out test set
  - Precision at top 5%: **70.0%** (versus 6.6% at random)
  - Capital gains leakage drop: **0.097** PR-AUC points
  - Five customer segments with weighted U.S. population sizes

---

## Prerequisites

- **Python 3.9 or higher** (tested on Python 3.13)
- **pip** (comes with Python)
- **~2 GB disk space** for outputs
- **~6 GB RAM** recommended (UMAP on 10K subsample uses ~2 GB peak)
- macOS, Linux, or Windows with WSL

Check your Python version:

```bash
python3 --version
```

---

## Setup

### Step 1 — Confirm you are in the project root

All commands below must be run from the `BasanthPR_TakeHomeProject/` directory — the one that contains `census-bureau.data`. If you are not already there:

```bash
cd path/to/BasanthPR_TakeHomeProject
```

Verify you are in the right place:

```bash
ls census-bureau.data census-bureau.columns
```

Both files should be listed. If you see "No such file or directory", you are in the wrong folder.

### Step 2 — Create a virtual environment (recommended)

This keeps the project dependencies isolated from your system Python.

```bash
python3 -m venv venv
```

Activate it:

- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```
- **Windows (Command Prompt):**
  ```bash
  venv\Scripts\activate.bat
  ```
- **Windows (PowerShell):**
  ```bash
  venv\Scripts\Activate.ps1
  ```

You should see `(venv)` at the start of your terminal prompt.

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages: pandas, scikit-learn, LightGBM, XGBoost, SHAP, Optuna, UMAP, HDBSCAN, kmodes, and supporting libraries. Expected install time: 3-8 minutes depending on your connection.

To verify key packages installed correctly:

```bash
python3 -c "import lightgbm, xgboost, shap, optuna, umap, hdbscan, kmodes; print('All packages OK')"
```

Expected output: `All packages OK`

---

## Running the Scripts

Run the three scripts in order from the project root. Each script prints section headers and key results to the console as it runs.

### Script 1 — EDA and preprocessing validation

```bash
python3 notebooks/eda.py
```

**What it does:** Loads and validates the raw data, produces 9 exploratory figures, then smoke-tests the full preprocessing pipeline.

**Expected runtime:** ~1 minute

**Key output you should see in the console:**

```
Shape: (199523, 42)

--- 2. Class Distribution ---
- 50000.    187141
50000+.      12382

--- Preprocessing Pipeline Validation ---
X_train: (99827, 34), y_train positive rate: 0.058
X_test:  (99696, 34), y_test positive rate:  0.066

EDA and preprocessing validation complete. Figures saved to outputs/figures/
```

**Figures produced in `outputs/figures/`:**
- `01_class_distribution.png` — the 15:1 class imbalance
- `02_missing_values.png` — "?" versus "Not in universe" distinction
- `03_age_distribution.png` — income by age
- `04_correlation_heatmap.png` — numeric feature correlations
- `05_capital_gains.png` — capital gains distribution and leakage context
- `06_education_vs_income.png` — income rate by education level
- `07_year_distribution.png` — records and income rate per survey year
- `08_cardinality.png` — unique value counts per column
- `09_occupation_industry_income.png` — top occupations/industries by income rate

---

### Script 2 — Classification models

```bash
python3 notebooks/classifier.py
```

**What it does:** Trains three models (Logistic Regression, LightGBM, XGBoost) with Optuna hyperparameter search, evaluates on the 1995 held-out test set, runs SHAP analysis, conducts the capital gains leakage experiment, and produces fairness metrics by sex and race.

**Expected runtime:** 10-20 minutes. The Optuna searches (25 trials each for LightGBM and XGBoost) dominate runtime. Progress is printed per trial.

**Key output you should see in the console:**

```
--- 2. Temporal Train/Test Split (1994 train, 1995 test) ---
Train: 99,827 rows, 5.82% positive
Test:  99,696 rows, 6.60% positive

--- 5. Model 2 - LightGBM (Primary Model) ---
Running Optuna search (25 trials)...
Best validation PR-AUC: 0.XXXX

LightGBM
  ROC-AUC:       0.9507
  PR-AUC:        0.6823  (primary)
  F1:            0.6242
  Precision:     0.6285
  Recall:        0.6199
  Precision@5%:  0.7004
  Precision@10%: 0.4932

--- 9. Capital Gains Leakage Experiment ---
  Full model PR-AUC:         0.6823
  Without capital features:  0.5853
  Drop in PR-AUC:            0.0970

--- 10. Fairness Analysis ---
Fairness by Sex:
  Female: ROC-AUC=0.9438, TPR=0.4148, pos_rate=0.0276
  Male:   ROC-AUC=0.9426, TPR=0.6802, pos_rate=0.1071
```

The exact Optuna trial results will vary slightly in order but the final test-set metrics are deterministic (fixed seed=42 throughout).

**Model metrics summary (printed at end):**

| Model | ROC-AUC | PR-AUC | F1 | Precision@5% |
|---|---|---|---|---|
| Logistic Regression | 0.9430 | 0.6177 | 0.5763 | 0.6396 |
| LightGBM | 0.9507 | 0.6823 | 0.6242 | 0.7004 |
| XGBoost | 0.9487 | 0.6730 | 0.6229 | 0.6932 |

**Figures produced in `outputs/figures/`:**
- `pr_curve_comparison.png` — all three PR curves on one plot (Figure 4 in the report)
- `pr_curve_lgbm.png`, `pr_curve_lr.png`, `pr_curve_xgb.png` — individual PR curves
- `roc_curve_lgbm.png`, `roc_curve_lr.png`, `roc_curve_xgb.png` — ROC curves
- `calibration_lgbm.png`, `calibration_lr.png`, `calibration_xgb.png` — calibration curves
- `confusion_matrix_lgbm.png`, `confusion_matrix_lr.png`, `confusion_matrix_xgb.png`
- `shap_summary_lgbm.png` — SHAP beeswarm plot for LightGBM
- `shap_bar_lgbm.png` — SHAP mean absolute importance bar chart
- `shap_waterfall_lgbm_high_confidence_tp.png` — SHAP waterfall for a high-confidence true positive
- `shap_waterfall_lgbm_false_negative.png` — SHAP waterfall for a missed positive
- `shap_waterfall_lgbm_borderline.png` — SHAP waterfall for a borderline prediction
- `feature_importance_comparison.png` — SHAP vs built-in importance side by side (Figure 5 in report)
- `model_comparison.png` — bar chart of all metrics across models
- `fairness_analysis.png` — ROC-AUC by sex and race

**Model files saved to `outputs/models/`:**
- `lgbm_model.pkl`, `xgb_model.pkl`, `logistic_regression.pkl`
- `metrics_comparison.csv` — the numbers in Table 1 of the report
- `fairness_analysis.csv` — the numbers in Table 2 of the report

---

### Script 3 — Customer segmentation

```bash
python3 notebooks/segmentation.py
```

**What it does:** Runs K-Prototypes (k=3 to 7, selects k=5) and UMAP+HDBSCAN on the full 199,523-record dataset. Profiles each segment, applies census sampling weights to estimate real U.S. population sizes, and assigns a persona name and marketing recommendation to each cluster.

**Expected runtime:** 5-12 minutes. UMAP runs on a 10,000-row subsample (the full 200K dataset would require >16 GB RAM).

**Key output you should see in the console — K-Prototypes segment profiles:**

```
--- 4. Segment Profiling & Persona Naming ---

K-Prototypes Segment Profiles (k=5)
 cluster  n_records  weighted_population  income_gt50k_pct  age_median
       0        427               747128              89.2        47.0
       1       5299              9267124              26.3        48.0
       2       3463              6242223              27.5        41.0
       3     188613            327925624               4.4        32.0
       4       1721              3063791              77.2        50.0

K-Prototypes Personas:
  Cluster 0: High-Earning Professionals
  Cluster 1: ...
  Cluster 2: ...
  Cluster 3: Students & Dependents
  Cluster 4: Affluent Decision-Makers

HDBSCAN found 22 clusters, X noise points
```

The persona names are generated from the profile data (income rate, age, capital flow, education), so the exact names may vary if profile values shift slightly between runs, but the underlying cluster statistics will match.

**Figures produced in `outputs/figures/`:**
- `seg_kproto_elbow.png` — K-Prototypes cost for k=3 to 7
- `seg_kproto_income_dist.png` — income distribution across the 5 clusters (Figure 6 in report)
- `seg_kproto_age_dist.png` — age distribution by cluster
- `seg_kproto_radar.png` — spider chart comparing clusters on 5 normalized dimensions
- `seg_feature_heatmap.png` — z-score heatmap of cluster means across numeric features
- `seg_umap_clusters.png` — 2D UMAP embedding colored by HDBSCAN cluster and income label

**Model files saved to `outputs/models/`:**
- `kprototypes_k5.pkl` — fitted K-Prototypes model
- `kproto_segment_profiles.csv` — the numbers behind Table 3 in the report
- `hdbscan_clusterer.pkl`, `umap_reducer.pkl`
- `hdbscan_segment_profiles.csv`

---

## Verifying the Results Match the Report

After running all three scripts, run this quick verification:

```bash
python3 - << 'EOF'
import pandas as pd

print("=== Classification Metrics (Table 1 in Report) ===")
metrics = pd.read_csv("outputs/models/metrics_comparison.csv", index_col=0)
print(metrics[["roc_auc", "pr_auc", "f1", "precision_at_5pct"]].round(4).to_string())

print("\n=== Segment Profiles (Table 3 in Report) ===")
segs = pd.read_csv("outputs/models/kproto_segment_profiles.csv")
print(segs[["cluster", "n_records", "weighted_population", "income_gt50k_pct", "age_median"]].to_string(index=False))

print("\n=== Fairness Analysis (Table 2 in Report) ===")
fair = pd.read_csv("outputs/models/fairness_analysis.csv")
print(fair[["attribute", "group", "n", "pos_rate", "roc_auc", "tpr"]].to_string(index=False))
EOF
```

Expected output:

```
=== Classification Metrics (Table 1 in Report) ===
                      roc_auc  pr_auc      f1  precision_at_5pct
Logistic Regression   0.9430  0.6177  0.5763             0.6396
LightGBM              0.9507  0.6823  0.6242             0.7004
XGBoost               0.9487  0.6730  0.6229             0.6932

=== Segment Profiles (Table 3 in Report) ===
 cluster  n_records  weighted_population  income_gt50k_pct  age_median
       0        427               747128              89.2        47.0
       1       5299              9267124              26.3        48.0
       2       3463              6242223              27.5        41.0
       3     188613            327925624               4.4        32.0
       4       1721              3063791              77.2        50.0

=== Fairness Analysis (Table 2 in Report) ===
 attribute                      group      n  pos_rate  roc_auc     tpr
       sex                     Female  52012    0.0276   0.9438  0.4148
       sex                       Male  47684    0.1071   0.9426  0.6802
      race  Amer Indian Aleut or Eskimo   1147    0.0244   0.9585  0.4286
      race  Asian or Pacific Islander   3294    0.0738   0.9521  0.6420
      race                      Black  10207    0.0315   0.9457  0.4224
      race                      Other   2405    0.0249   0.9783  0.6500
      race                      White  82643    0.0713   0.9505  0.6326
```

---

## Project Structure

```
BasanthPR_TakeHomeProject/
├── census-bureau.data            # 199,523 rows, comma-delimited
├── census-bureau.columns         # 42 column names, one per line
├── requirements.txt
├── README.md                     # This file
├── Basanth_Periyapatna_Roopa_Kumar_JPMC_TakeHomeProject.docx  # Report
├── src/
│   ├── preprocessing.py          # load_data, prep, fill_missing, split_by_year
│   ├── features.py               # add_features, CategoricalEncoder, standardize
│   ├── evaluation.py             # score_model, plot_pr_curve, plot_shap, fairness_by_group
│   └── utils.py                  # Paths, logging, timing helpers
├── notebooks/
│   ├── eda.py                    # Run first
│   ├── classifier.py             # Run second
│   └── segmentation.py          # Run third
└── outputs/
    ├── figures/                  # 39 PNG plots
    └── models/                   # 10 model/data files
```

---

## Key Design Decisions (Brief)

**Temporal split — not random.** The dataset spans 1994 and 1995. Training on 1994 and testing on 1995 simulates real deployment: the model is always trained on past data and scored on future data. A random split would let future-data patterns leak into training.

**PR-AUC as primary metric.** With 93.8% negative and 6.2% positive, accuracy is meaningless — a model that predicts "no" every time scores 93.8%. PR-AUC measures how well the model ranks the minority class across all thresholds, which directly corresponds to targeting efficiency.

**Census sampling weights.** Column 25 (named `weight`) is a CPS stratified sampling weight representing how many real U.S. people each survey record corresponds to. It is passed as `sample_weight` during model fitting and weighted metric evaluation so the model reflects the actual population distribution, not the survey sampling scheme.

**"?" versus "Not in universe".** The raw data contains two distinct types of absence. A `?` means the respondent did not answer — it is genuinely missing and imputed. "Not in universe" means the question did not apply to that person (e.g., occupation for a child). It is kept as a category because it carries predictive signal.

**K-Prototypes for segmentation.** The dataset is ~75% categorical. K-Means on one-hot encoded data produces meaningless clusters in high-dimensional sparse space. K-Prototypes uses Euclidean distance for numeric features and Hamming distance for categoricals — the right tool for mixed data.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'kmodes'`**
```bash
pip install kmodes
```

**`ModuleNotFoundError: No module named 'umap'`**
```bash
pip install umap-learn
```

**`ModuleNotFoundError: No module named 'hdbscan'`**
```bash
pip install hdbscan
```

**Script prints "UMAP/HDBSCAN not installed: Skipping."**
Install both: `pip install umap-learn hdbscan`. The K-Prototypes section still runs without them.

**`FileNotFoundError: census-bureau.data`**
You are not running from the project root. `cd` into `BasanthPR_TakeHomeProject/` before running any script.

**UMAP crashes or runs out of memory**
UMAP runs on a 10,000-row subsample to keep peak memory under ~4 GB. If it still crashes, reduce `N_UMAP` in `notebooks/segmentation.py` line 214 from `10000` to `5000`.

**LightGBM or XGBoost Optuna runs very slowly**
Each model runs 25 Optuna trials on 80K training rows. On a machine without multiple CPU cores, this can take 30+ minutes. To reduce runtime, lower `n_trials=25` to `n_trials=10` in `notebooks/classifier.py` lines 222 and 287. Metrics will be slightly lower but still representative.

**Results differ from the report**
Small differences (±0.001) in PR-AUC across runs are expected if your library versions differ from those used to produce the report (Python 3.13, LightGBM 4.x, scikit-learn 1.x). The random seed is fixed at 42 throughout. Larger differences would indicate a library version incompatibility — check `pip show lightgbm scikit-learn` and compare with `requirements.txt`.
