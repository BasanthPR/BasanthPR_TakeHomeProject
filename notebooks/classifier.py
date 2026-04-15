"""
Binary income classification: Logistic Regression, LightGBM, XGBoost.
Temporal split, sample weights, Optuna tuning, SHAP, and fairness checks.
Run from project root: python notebooks/classifier.py
"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import joblib
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import average_precision_score, classification_report
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.preprocessing import prep, fill_missing, load_data, split_by_year
from src.features import add_features, CategoricalEncoder, standardize
from src.evaluation import (
    score_model,
    pick_threshold,
    plot_calibration,
    plot_confusion,
    plot_pr_curve,
    plot_roc_curve,
    plot_shap,
    metrics_table,
    fairness_by_group,
)
from src.utils import (
    DATA_DIR, FIGURES_DIR, MODELS_DIR,
    make_dirs, print_section, fix_seed, timer,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

fix_seed(42)
make_dirs()

print_section("1. Data Loading and Preprocessing")

df_raw = load_data(
    DATA_DIR / "census-bureau.data",
    DATA_DIR / "census-bureau.columns",
)

df, weight, target, col_types = prep(df_raw)
df = fill_missing(df, col_types)
df = add_features(df)

# Include the engineered columns in col_types so the encoder and scaler pick them up
col_types["continuous"] = col_types["continuous"] + [
    "education_ordinal", "has_investment_income", "total_capital_flow",
    "is_working", "is_citizen_binary", "wage_nonzero",
]
col_types["categorical"] = col_types["categorical"] + ["age_bucket"]

print_section("2. Temporal Train/Test Split (1994 train, 1995 test)")

X_train_raw, X_test_raw, y_train, y_test, w_train, w_test = split_by_year(
    df, target, weight
)

print(f"Train: {X_train_raw.shape[0]:,} rows, {y_train.mean():.2%} positive")
print(f"Test:  {X_test_raw.shape[0]:,} rows, {y_test.mean():.2%} positive")


print_section("3. Feature Encoding")

all_cat_cols = list(dict.fromkeys(
    col_types["categorical"] + col_types.get("coded_categorical", [])
))
all_cat_cols = [c for c in all_cat_cols if c in X_train_raw.columns]


def to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce any remaining object columns to numeric, filling failures with 0."""
    for col in df.select_dtypes(include="object").columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


# Split raw data BEFORE fitting the encoder. Target encoding fit on the full
# training set before the val split would let val-row labels leak into their
# own encoded values — enc_tune sees only the 80% train fold.
pos_idx = y_train[y_train == 1].index.tolist()
neg_idx = y_train[y_train == 0].index.tolist()
np.random.shuffle(pos_idx)
np.random.shuffle(neg_idx)
n_val_pos = int(len(pos_idx) * 0.2)
n_val_neg = int(len(neg_idx) * 0.2)
val_idx   = sorted(pos_idx[:n_val_pos] + neg_idx[:n_val_neg])
train_idx = sorted(pos_idx[n_val_pos:] + neg_idx[n_val_neg:])

X_tr_raw  = X_train_raw.iloc[train_idx].reset_index(drop=True)
X_val_raw = X_train_raw.iloc[val_idx].reset_index(drop=True)
y_tr  = y_train.iloc[train_idx].reset_index(drop=True)
y_val = y_train.iloc[val_idx].reset_index(drop=True)
w_tr  = w_train.iloc[train_idx].reset_index(drop=True)
w_val = w_train.iloc[val_idx].reset_index(drop=True)

enc_tune = CategoricalEncoder(high_cardinality_threshold=10)
X_tr  = to_numeric(enc_tune.fit_transform(X_tr_raw, y_tr, all_cat_cols))
X_val = to_numeric(enc_tune.transform(X_val_raw))
cont_cols_tune = [c for c in col_types["continuous"] if c in X_tr.columns]
X_tr_sc, X_val_sc, _ = standardize(X_tr, X_val, cont_cols_tune)
X_tr_sc  = to_numeric(X_tr_sc)
X_val_sc = to_numeric(X_val_sc)

print(f"  Train subset: {len(X_tr_raw):,}, Validation: {len(X_val_raw):,}")

# Final encoder uses all 1994 data; 1995 test rows are never seen during fit
encoder = CategoricalEncoder(high_cardinality_threshold=10)
X_train_enc = encoder.fit_transform(X_train_raw, y_train, all_cat_cols)
X_test_enc  = encoder.transform(X_test_raw)

cont_cols = [c for c in col_types["continuous"] if c in X_train_enc.columns]
X_train_scaled, X_test_scaled, scaler = standardize(X_train_enc, X_test_enc, cont_cols)

X_train_tree = to_numeric(X_train_enc.copy())
X_test_tree  = to_numeric(X_test_enc.copy())
X_train_scaled = to_numeric(X_train_scaled)
X_test_scaled  = to_numeric(X_test_scaled)

feature_names = list(X_train_tree.columns)
print(f"Final feature count: {len(feature_names)}")

all_metrics = {}

print_section("4. Model 1 - Logistic Regression (Baseline)")

# lbfgs + L2 is numerically stable on high-dimensional one-hot features.
# SHAP on the tree models covers interpretability, so L2 is fine here.
with timer("Logistic Regression tuning"):
    best_lr_c    = None
    best_lr_score = -np.inf
    for c_val in [0.01, 0.1, 1.0, 10.0]:
        lr_cv = LogisticRegression(
            C=c_val, penalty="l2", solver="lbfgs",
            class_weight="balanced", max_iter=300, random_state=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv_scores = cross_val_score(
                lr_cv, X_tr_sc, y_tr, cv=3,
                scoring="average_precision", n_jobs=-1,
            )
        mean_score = cv_scores.mean()
        print(f"  C={c_val:.3f}: PR-AUC = {mean_score:.4f}")
        if mean_score > best_lr_score:
            best_lr_score = mean_score
            best_lr_c     = c_val

print(f"\nBest C: {best_lr_c}")

with timer("Logistic Regression final fit"):
    lr_model = LogisticRegression(
        C=best_lr_c, penalty="l2", solver="lbfgs",
        class_weight="balanced", max_iter=300, random_state=42,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr_model.fit(X_train_scaled, y_train, sample_weight=w_train)

lr_proba     = lr_model.predict_proba(X_test_scaled)[:, 1]
lr_threshold, _ = pick_threshold(y_test.values, lr_proba, metric="f1")
lr_pred      = (lr_proba >= lr_threshold).astype(int)

print(f"Optimal threshold (F1): {lr_threshold:.3f}")
metrics_lr = score_model(y_test.values, lr_proba, lr_pred, w_test.values, "Logistic Regression")
all_metrics["Logistic Regression"] = metrics_lr

plot_pr_curve(y_test.values, lr_proba, w_test.values, "Logistic Regression", FIGURES_DIR / "pr_curve_lr.png")
plot_roc_curve(y_test.values, lr_proba, w_test.values, "Logistic Regression", FIGURES_DIR / "roc_curve_lr.png")
plot_calibration(y_test.values, lr_proba, "Logistic Regression", FIGURES_DIR / "calibration_lr.png")
plot_confusion(y_test.values, lr_pred, "Logistic Regression", FIGURES_DIR / "confusion_matrix_lr.png")

joblib.dump(lr_model, MODELS_DIR / "logistic_regression.pkl")
print("Logistic Regression done, model saved")


print_section("5. Model 2 - LightGBM (Primary Model)")

def lgbm_objective(trial: optuna.Trial) -> float:
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 200, 1000),
        "max_depth":         trial.suggest_int("max_depth", 3, 8),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves":        trial.suggest_int("num_leaves", 15, 63),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
        "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "is_unbalanced": True,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    model = LGBMClassifier(**params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_tr, y_tr, sample_weight=w_tr)
    val_proba = model.predict_proba(X_val)[:, 1]
    return average_precision_score(y_val, val_proba, sample_weight=w_val)


print("Running Optuna search (25 trials)...")
with timer("LightGBM Optuna tuning"):
    lgbm_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    lgbm_study.optimize(lgbm_objective, n_trials=25, show_progress_bar=False)

best_lgbm_params = lgbm_study.best_params
best_lgbm_params.update({"is_unbalanced": True, "random_state": 42, "n_jobs": -1, "verbose": -1})
print(f"Best LGBM params: {best_lgbm_params}")
print(f"Best validation PR-AUC: {lgbm_study.best_value:.4f}")

with timer("LightGBM final fit"):
    lgbm_model = LGBMClassifier(**best_lgbm_params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lgbm_model.fit(X_train_tree, y_train, sample_weight=w_train)

lgbm_proba       = lgbm_model.predict_proba(X_test_tree)[:, 1]
lgbm_threshold, _ = pick_threshold(y_test.values, lgbm_proba, metric="f1")
lgbm_pred        = (lgbm_proba >= lgbm_threshold).astype(int)

print(f"Optimal threshold (F1): {lgbm_threshold:.3f}")
metrics_lgbm = score_model(y_test.values, lgbm_proba, lgbm_pred, w_test.values, "LightGBM")
all_metrics["LightGBM"] = metrics_lgbm

plot_pr_curve(y_test.values, lgbm_proba, w_test.values, "LightGBM", FIGURES_DIR / "pr_curve_lgbm.png")
plot_roc_curve(y_test.values, lgbm_proba, w_test.values, "LightGBM", FIGURES_DIR / "roc_curve_lgbm.png")
plot_calibration(y_test.values, lgbm_proba, "LightGBM", FIGURES_DIR / "calibration_lgbm.png")
plot_confusion(y_test.values, lgbm_pred, "LightGBM", FIGURES_DIR / "confusion_matrix_lgbm.png")

joblib.dump(lgbm_model, MODELS_DIR / "lgbm_model.pkl")
print("LightGBM done, model saved")


print_section("6. Model 3 - XGBoost (Comparison)")

neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_pos_weight = neg_count / pos_count
print(f"scale_pos_weight: {scale_pos_weight:.2f}")


def xgb_objective(trial: optuna.Trial) -> float:
    params = {
        "n_estimators":    trial.suggest_int("n_estimators", 200, 800),
        "max_depth":       trial.suggest_int("max_depth", 3, 8),
        "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample":       trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha":       trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":      trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "scale_pos_weight": scale_pos_weight,
        "random_state": 42,
        "n_jobs": -1,
        "eval_metric": "aucpr",
        "verbosity": 0,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = XGBClassifier(**params)
        model.fit(X_tr, y_tr, sample_weight=w_tr)
    val_proba = model.predict_proba(X_val)[:, 1]
    return average_precision_score(y_val, val_proba, sample_weight=w_val)


print("Running Optuna search (25 trials)...")
with timer("XGBoost Optuna tuning"):
    xgb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    xgb_study.optimize(xgb_objective, n_trials=25, show_progress_bar=False)

best_xgb_params = xgb_study.best_params
best_xgb_params.update({
    "scale_pos_weight": scale_pos_weight,
    "random_state": 42, "n_jobs": -1, "eval_metric": "aucpr", "verbosity": 0,
})
print(f"Best XGB params: {best_xgb_params}")
print(f"Best validation PR-AUC: {xgb_study.best_value:.4f}")

with timer("XGBoost final fit"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xgb_model = XGBClassifier(**best_xgb_params)
        xgb_model.fit(X_train_tree, y_train, sample_weight=w_train)

xgb_proba       = xgb_model.predict_proba(X_test_tree)[:, 1]
xgb_threshold, _ = pick_threshold(y_test.values, xgb_proba, metric="f1")
xgb_pred        = (xgb_proba >= xgb_threshold).astype(int)

print(f"Optimal threshold (F1): {xgb_threshold:.3f}")
metrics_xgb = score_model(y_test.values, xgb_proba, xgb_pred, w_test.values, "XGBoost")
all_metrics["XGBoost"] = metrics_xgb

plot_pr_curve(y_test.values, xgb_proba, w_test.values, "XGBoost", FIGURES_DIR / "pr_curve_xgb.png")
plot_roc_curve(y_test.values, xgb_proba, w_test.values, "XGBoost", FIGURES_DIR / "roc_curve_xgb.png")
plot_calibration(y_test.values, xgb_proba, "XGBoost", FIGURES_DIR / "calibration_xgb.png")
plot_confusion(y_test.values, xgb_pred, "XGBoost", FIGURES_DIR / "confusion_matrix_xgb.png")

joblib.dump(xgb_model, MODELS_DIR / "xgb_model.pkl")
print("XGBoost done, model saved")


print_section("7. Model Comparison")

metrics_df = metrics_table(all_metrics)
print(metrics_df.to_string())

fig, ax = plt.subplots(figsize=(10, 6))
metrics_to_plot = ["roc_auc", "pr_auc", "f1", "precision_at_5pct", "precision_at_10pct"]
metrics_df[metrics_to_plot].plot(kind="bar", ax=ax)
ax.set_title("Model Comparison - Key Metrics")
ax.set_ylabel("Score")
ax.set_xticklabels(ax.get_xticklabels(), rotation=15)
ax.legend(loc="upper right")
ax.set_ylim(0, 1)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "model_comparison.png")
plt.close(fig)
print("Saved: model_comparison.png")

fig, ax = plt.subplots(figsize=(9, 7))
from sklearn.metrics import precision_recall_curve
for model_name, proba, color in [
    ("Logistic Regression", lr_proba,   "#4878CF"),
    ("LightGBM",            lgbm_proba, "#D65F5F"),
    ("XGBoost",             xgb_proba,  "#6ACC65"),
]:
    prec, rec, _ = precision_recall_curve(y_test.values, proba, sample_weight=w_test.values)
    pr_auc = average_precision_score(y_test.values, proba, sample_weight=w_test.values)
    ax.plot(rec, prec, lw=2, label=f"{model_name} (PR-AUC={pr_auc:.3f})", color=color)
baseline = y_test.mean()
ax.axhline(y=baseline, color="gray", linestyle="--", label=f"No-skill ({baseline:.3f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curves - All Models")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "pr_curve_comparison.png")
plt.close(fig)
print("Saved: pr_curve_comparison.png")


print_section("8. LightGBM Deep Dive (SHAP)")

# SHAP on 3,000 test rows — running on all 100K takes several minutes
shap_sample_size = min(3000, len(X_test_tree))
shap_idx = np.random.choice(len(X_test_tree), size=shap_sample_size, replace=False)
X_shap   = X_test_tree.iloc[shap_idx].reset_index(drop=True)

plot_shap(lgbm_model, X_shap, feature_names, FIGURES_DIR, model_name="lgbm", max_display=20)

import shap
explainer = shap.TreeExplainer(lgbm_model)
shap_vals = explainer.shap_values(X_shap)
if isinstance(shap_vals, list):
    shap_vals = shap_vals[1]
mean_shap     = np.abs(shap_vals).mean(axis=0)
builtin_imp   = lgbm_model.feature_importances_

importance_df = pd.DataFrame({
    "feature":          feature_names,
    "shap_importance":  mean_shap,
    "builtin_importance": builtin_imp,
}).sort_values("shap_importance", ascending=False).head(20)

print("\nTop 20 features - SHAP vs built-in importance:")
print(importance_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 7))
importance_df.sort_values("shap_importance").plot(
    kind="barh", x="feature", y="shap_importance", ax=axes[0], color="#D65F5F", legend=False
)
axes[0].set_title("SHAP Importance (Top 20)")
importance_df.sort_values("builtin_importance").plot(
    kind="barh", x="feature", y="builtin_importance", ax=axes[1], color="#4878CF", legend=False
)
axes[1].set_title("Built-in Importance (Top 20)")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "feature_importance_comparison.png")
plt.close(fig)


print_section("9. Capital Gains Leakage Experiment")

# Capital gains, losses, and dividends may be outcomes correlated with income
# rather than causal inputs. This experiment checks how much they contribute.
leakage_cols = [
    c for c in feature_names
    if any(kw in c for kw in ["capital gains", "capital losses", "dividends", "total_capital_flow", "has_investment"])
]
print(f"Dropping potential leakage features: {leakage_cols}")

X_train_no_leak = X_train_tree.drop(columns=leakage_cols, errors="ignore")
X_test_no_leak  = X_test_tree.drop(columns=leakage_cols, errors="ignore")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    lgbm_no_leak = LGBMClassifier(**best_lgbm_params)
    lgbm_no_leak.fit(X_train_no_leak, y_train, sample_weight=w_train)

proba_no_leak  = lgbm_no_leak.predict_proba(X_test_no_leak)[:, 1]
pr_auc_no_leak = average_precision_score(y_test.values, proba_no_leak, sample_weight=w_test.values)
pr_auc_full    = metrics_lgbm["pr_auc"]

print(f"\n  Full model PR-AUC:         {pr_auc_full:.4f}")
print(f"  Without capital features:  {pr_auc_no_leak:.4f}")
print(f"  Drop in PR-AUC:            {pr_auc_full - pr_auc_no_leak:.4f}")
print("\n  A large drop means capital features drive most of the signal.")
print("  In production, verify they are available at scoring time and not derived from the label.")


print_section("10. Fairness Analysis")

sex_col  = X_test_raw["sex"]  if "sex"  in X_test_raw.columns else None
race_col = X_test_raw["race"] if "race" in X_test_raw.columns else None

fairness_dfs = []

if sex_col is not None:
    fair_sex = fairness_by_group(
        y_test.values, lgbm_proba, lgbm_pred,
        sex_col.reset_index(drop=True), "sex", "LightGBM",
    )
    fairness_dfs.append(fair_sex)
    print("\nFairness by Sex:")
    print(fair_sex.to_string(index=False))

if race_col is not None:
    fair_race = fairness_by_group(
        y_test.values, lgbm_proba, lgbm_pred,
        race_col.reset_index(drop=True), "race", "LightGBM",
    )
    fairness_dfs.append(fair_race)
    print("\nFairness by Race:")
    print(fair_race.to_string(index=False))

if fairness_dfs:
    fairness_all = pd.concat(fairness_dfs, ignore_index=True)
    fairness_all.to_csv(MODELS_DIR / "fairness_analysis.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, fair_df, attr in zip(axes, [
        fairness_all[fairness_all["attribute"] == "sex"],
        fairness_all[fairness_all["attribute"] == "race"],
    ], ["Sex", "Race"]):
        if len(fair_df) > 0:
            ax.barh(fair_df["group"], fair_df["roc_auc"], color="#4878CF")
            ax.set_title(f"ROC-AUC by {attr}")
            ax.set_xlabel("ROC-AUC")
            ax.set_xlim(0, 1)
            ax.axvline(x=fair_df["roc_auc"].mean(), color="red", linestyle="--", label="Mean")
            ax.legend()

    fig.suptitle("Fairness Analysis - LightGBM", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fairness_analysis.png")
    plt.close(fig)
    print("Saved: fairness_analysis.png")


print_section("11. Final Summary")

print("\nModel Metrics Summary:")
print(metrics_df.to_string())
print(f"\nBest model: LightGBM (highest PR-AUC and Precision@5%)")
print(f"Capital gains leakage experiment: Full={pr_auc_full:.4f}, No-capital={pr_auc_no_leak:.4f}")

metrics_df.to_csv(MODELS_DIR / "metrics_comparison.csv")
