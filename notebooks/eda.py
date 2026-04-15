"""
EDA and preprocessing validation for Census Income KDD.
Saves figures to outputs/figures/. Run from project root: python notebooks/eda.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocessing import prep, fill_missing, load_data, split_by_year
from src.utils import FIGURES_DIR, DATA_DIR, make_dirs, print_section, setup_logging

setup_logging()
logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", palette="muted")
make_dirs()


print_section("1. Loading Raw Data")

df_raw = load_data(
    DATA_DIR / "census-bureau.data",
    DATA_DIR / "census-bureau.columns",
)

print(f"Shape: {df_raw.shape}")
print(f"\nDtypes:\n{df_raw.dtypes.value_counts()}")
print(f"\nFirst 5 rows:\n{df_raw.head().to_string()}")
print(f"\nLast 5 rows:\n{df_raw.tail().to_string()}")
print(f"\nDescribe (numeric):\n{df_raw.describe().to_string()}")


print_section("2. Class Distribution")

label_counts = df_raw["label"].value_counts()
label_pct    = df_raw["label"].value_counts(normalize=True) * 100
print(label_counts)
print(label_pct.round(2))

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(
    ["<=50K (majority)", ">50K (minority)"],
    [label_counts.get("- 50000.", 0), label_counts.get("50000+.", 0)],
    color=["#4878CF", "#D65F5F"],
    edgecolor="white",
    linewidth=1.2,
)
for bar, pct in zip(bars, [label_pct.get("- 50000.", 0), label_pct.get("50000+.", 0)]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 500,
        f"{pct:.1f}%",
        ha="center",
        va="bottom",
        fontweight="bold",
    )
ax.set_title("Target Class Distribution (15:1 imbalance)")
ax.set_ylabel("Count")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
fig.tight_layout()
fig.savefig(FIGURES_DIR / "01_class_distribution.png")
plt.close(fig)
print("Saved: 01_class_distribution.png")


print_section("3. Missing Values: '?' vs 'Not in universe'")

# "?" is genuinely missing data; load_data already converts it to NaN via na_values=["?"]
# "Not in universe" means the question doesn't apply to that person — it stays as a category
question_mark_counts = df_raw.isnull().sum().sort_values(ascending=False)
question_mark_counts = question_mark_counts[question_mark_counts > 0]

niu_counts = (df_raw == "Not in universe").sum().sort_values(ascending=False)
niu_counts = niu_counts[niu_counts > 0]

print("Columns with '?' (genuinely missing):")
print(question_mark_counts.to_string())
print("\nColumns with 'Not in universe' (inapplicable, not missing):")
print(niu_counts.head(15).to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

if len(question_mark_counts) > 0:
    axes[0].barh(question_mark_counts.index, question_mark_counts.values, color="#D65F5F")
    axes[0].set_title("'?' Values (Genuinely Missing)")
    axes[0].set_xlabel("Count")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
else:
    axes[0].text(0.5, 0.5, "No ? values", ha="center")

axes[1].barh(niu_counts.head(15).index, niu_counts.head(15).values, color="#4878CF")
axes[1].set_title("'Not in universe' Values (valid category, question does not apply)")
axes[1].set_xlabel("Count")
axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

fig.suptitle("Missing Data: Two Distinct Types", fontweight="bold")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "02_missing_values.png")
plt.close(fig)
print("Saved: 02_missing_values.png")


print_section("4. Age Distribution by Income Label")

df_plot = df_raw.copy()
df_plot["income"] = df_plot["label"].str.strip()

fig, ax = plt.subplots(figsize=(12, 5))
for label, color in [("- 50000.", "#4878CF"), ("50000+.", "#D65F5F")]:
    subset = df_plot[df_plot["income"] == label]["age"]
    ax.hist(subset, bins=50, alpha=0.6, label=f"{label.strip()}", color=color, density=True)

# Ages 0-14 are all <=50K by definition — including them inflates the apparent imbalance
ax.axvline(x=14, color="gray", linestyle="--", alpha=0.7, label="Age 14 (child cutoff)")
ax.set_title("Age Distribution by Income (ages 0-14 all earn <=50K by definition)")
ax.set_xlabel("Age")
ax.set_ylabel("Density")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "03_age_distribution.png")
plt.close(fig)
print("Saved: 03_age_distribution.png")


print_section("5. Correlation Heatmap (Numeric Features)")

numeric_cols = [
    "age", "wage per hour", "capital gains", "capital losses",
    "dividends from stocks", "weeks worked in year",
    "num persons worked for employer",
]
numeric_cols = [c for c in numeric_cols if c in df_raw.columns]

corr = df_raw[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f",
    cmap="RdBu_r", center=0, square=True, ax=ax,
    cbar_kws={"shrink": 0.8},
)
ax.set_title("Correlation Heatmap - Numeric Features")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "04_correlation_heatmap.png")
plt.close(fig)
print("Saved: 04_correlation_heatmap.png")


print_section("6. Capital Gains Distribution (Potential Leakage)")

cap_gains   = df_raw["capital gains"].copy()
nonzero_pct = (cap_gains > 0).mean() * 100
print(f"Records with capital gains > 0: {nonzero_pct:.1f}%")
print("Capital gains correlate with income as a consequence, not a cause.")
print("These are powerful predictors but worth flagging as potential leakage in production.")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(cap_gains[cap_gains == 0], bins=1, color="#4878CF", alpha=0.7)
axes[0].hist(cap_gains[cap_gains > 0], bins=50, color="#D65F5F", alpha=0.7)
axes[0].set_title(f"Capital Gains Distribution ({100 - nonzero_pct:.1f}% are zero)")
axes[0].set_xlabel("Capital Gains ($)")
axes[0].set_ylabel("Count")

for label, color in [("- 50000.", "#4878CF"), ("50000+.", "#D65F5F")]:
    mask = (df_plot["income"] == label) & (cap_gains > 0)
    axes[1].hist(
        cap_gains[mask], bins=40, alpha=0.6,
        label=f"{label.strip()} (non-zero only)", color=color, density=True,
    )
axes[1].set_title("Capital Gains by Income Class (non-zero records only)")
axes[1].set_xlabel("Capital Gains ($)")
axes[1].set_ylabel("Density")
axes[1].legend()

fig.tight_layout()
fig.savefig(FIGURES_DIR / "05_capital_gains.png")
plt.close(fig)
print("Saved: 05_capital_gains.png")


print_section("7. Education vs Income")

edu_order = [
    "Children", "Less than 1st grade", "1st 2nd 3rd or 4th grade",
    "5th or 6th grade", "7th and 8th grade", "9th grade", "10th grade",
    "11th grade", "12th grade no diploma", "High school graduate",
    "Some college but no degree", "Associates degree-occup /vocational",
    "Associates degree-academic program", "Bachelors degree(BA AB BS)",
    "Masters degree(MA MS MEng MEd MSW MBA)",
    "Prof school degree (MD DDS DVM LLB JD)",
    "Doctorate degree(PhD EdD)",
]
edu_order = [e for e in edu_order if e in df_raw["education"].unique()]

edu_income = (
    df_plot.groupby(["education", "income"])
    .size()
    .unstack(fill_value=0)
)
edu_income     = edu_income.reindex([e for e in edu_order if e in edu_income.index])
edu_income_pct = edu_income.div(edu_income.sum(axis=1), axis=0)

fig, ax = plt.subplots(figsize=(12, 7))
edu_income_pct.plot(kind="barh", stacked=True, ax=ax, color=["#4878CF", "#D65F5F"])
ax.set_title("Income Distribution by Education Level (higher education means higher >50K rate)")
ax.set_xlabel("Proportion")
ax.legend(["<=50K", ">50K"], loc="lower right")
ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "06_education_vs_income.png")
plt.close(fig)
print("Saved: 06_education_vs_income.png")


print_section("8. Year Distribution (Temporal Split Check)")

year_counts    = df_raw["year"].value_counts().sort_index()
print(year_counts)

year_income    = df_plot.groupby(["year", "income"]).size().unstack(fill_value=0)
year_income_pct = year_income.div(year_income.sum(axis=1), axis=0)
print(f"\nIncome rate by year:\n{year_income_pct.round(4).to_string()}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
year_counts.plot(kind="bar", ax=axes[0], color=["#4878CF", "#6ACC65"])
axes[0].set_title("Records by Survey Year")
axes[0].set_xlabel("Year")
axes[0].set_ylabel("Count")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)

year_income_pct.plot(kind="bar", stacked=True, ax=axes[1], color=["#4878CF", "#D65F5F"])
axes[1].set_title("Income Rate by Year (Train = 94, Test = 95)")
axes[1].set_xlabel("Year")
axes[1].set_ylabel("Proportion")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
axes[1].legend(["<=50K", ">50K"])

fig.tight_layout()
fig.savefig(FIGURES_DIR / "07_year_distribution.png")
plt.close(fig)
print("Saved: 07_year_distribution.png")


print_section("9. Categorical Column Value Distributions")

cat_cols = df_raw.select_dtypes(include="object").columns.tolist()
cat_cols = [c for c in cat_cols if c != "label"]

print(f"Categorical columns ({len(cat_cols)}):")
for col in cat_cols:
    top = df_raw[col].value_counts().head(10)
    print(f"\n  {col} ({df_raw[col].nunique()} unique):")
    print(top.to_string())


print_section("9b. Top Occupations and Industries by Income Rate (Working Adults)")

# Restrict to working adults — non-working records are all <=50K and would
# drag down the income rate for every occupation and industry group
working_mask = df_raw["weeks worked in year"] > 0
df_working   = df_plot[working_mask.values].copy()
print(f"Working adults (weeks worked > 0): {len(df_working):,} of {len(df_plot):,} total")

MIN_COUNT = 200


def top_by_income_rate(df: pd.DataFrame, col: str, n: int = 10) -> pd.DataFrame:
    """Fraction earning >50K per group, limited to groups with at least MIN_COUNT records."""
    return (
        df.groupby(col)["income"]
        .agg(income_rate=lambda x: (x == "50000+.").mean(), count="count")
        .reset_index()
        .query("count >= @MIN_COUNT")
        .sort_values("income_rate", ascending=False)
        .head(n)
    )


occ_top = top_by_income_rate(df_working, "major occupation code")
ind_top = top_by_income_rate(df_working, "major industry code")

print("\nTop occupations by >50K rate (working adults, n >= 200):")
print(occ_top[["major occupation code", "count", "income_rate"]].to_string(index=False))
print("\nTop industries by >50K rate (working adults, n >= 200):")
print(ind_top[["major industry code", "count", "income_rate"]].to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
overall_rate = (df_plot["income"] == "50000+.").mean()

for ax, top_df, col, title in [
    (axes[0], occ_top, "major occupation code", "Top Occupations by >50K Rate"),
    (axes[1], ind_top, "major industry code",   "Top Industries by >50K Rate"),
]:
    top_sorted = top_df.sort_values("income_rate")
    ax.barh(top_sorted[col].astype(str), top_sorted["income_rate"] * 100,
            color="#D65F5F", edgecolor="white", linewidth=0.8)
    ax.axvline(x=overall_rate * 100, color="gray", linestyle="--", alpha=0.7,
               label=f"Overall rate ({overall_rate:.1%})")
    ax.set_xlabel(">50K Income Rate (%)")
    ax.set_title(f"{title} (working adults, n >= {MIN_COUNT})")
    ax.legend(fontsize=8)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

fig.suptitle("Income Rate by Occupation and Industry", fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "09_occupation_industry_income.png", bbox_inches="tight")
plt.close(fig)
print("Saved: 09_occupation_industry_income.png")


print_section("10. Cardinality and Constant Feature Analysis")

cardinality = df_raw.nunique().sort_values(ascending=False)
print("High cardinality columns (>20 unique values):")
print(cardinality[cardinality > 20].to_string())
print("\nNear-constant columns (<5 unique values):")
print(cardinality[cardinality < 5].to_string())

dominant_pct  = df_raw.apply(lambda col: col.value_counts(normalize=True).max())
near_constant = dominant_pct[dominant_pct > 0.95].sort_values(ascending=False)
print(f"\nColumns where top value exceeds 95% of rows:")
print(near_constant.to_string())

fig, ax = plt.subplots(figsize=(12, 6))
cardinality.sort_values(ascending=True).plot(kind="barh", ax=ax, color="#4878CF")
ax.set_title("Column Cardinality (unique values per column)")
ax.set_xlabel("Number of Unique Values")
ax.axvline(x=10, color="orange", linestyle="--", label="One-hot / target-encode boundary (10)")
ax.axvline(x=20, color="red",    linestyle="--", alpha=0.5, label="High cardinality threshold (20)")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "08_cardinality.png")
plt.close(fig)
print("Saved: 08_cardinality.png")


print_section("Preprocessing Pipeline Validation")

df_clean, weight, target, col_types = prep(df_raw.copy())
df_clean = fill_missing(df_clean, col_types)

X_train, X_test, y_train, y_test, w_train, w_test = split_by_year(
    df_clean, target, weight
)

print(f"X_train: {X_train.shape}, y_train positive rate: {y_train.mean():.3f}")
print(f"X_test:  {X_test.shape}, y_test positive rate:  {y_test.mean():.3f}")
print(f"w_train mean: {w_train.mean():.1f}, w_test mean: {w_test.mean():.1f}")
print(f"\nColumn types: {col_types}")
print(f"\nRemaining NaN values in X_train: {X_train.isna().sum().sum()}")
print(f"Remaining NaN values in X_test:  {X_test.isna().sum().sum()}")

print("\nEDA and preprocessing validation complete. Figures saved to outputs/figures/")
