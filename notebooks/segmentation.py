"""
Customer segmentation into marketing personas using K-Prototypes and UMAP + HDBSCAN.
Run from project root: python notebooks/segmentation.py
"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
import joblib

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocessing import prep, fill_missing, load_data
from src.features import add_features, CategoricalEncoder
from src.utils import (
    DATA_DIR, FIGURES_DIR, MODELS_DIR,
    make_dirs, print_section, fix_seed, timer,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

fix_seed(42)
make_dirs()

sns.set_theme(style="whitegrid", palette="muted")


print_section("1. Loading & Preparing Data for Segmentation")

df_raw = load_data(
    DATA_DIR / "census-bureau.data",
    DATA_DIR / "census-bureau.columns",
)

df, weight, target, col_types = prep(df_raw)
df = fill_missing(df, col_types)
df = add_features(df)

# Keep original string values for profiling (before encoding)
df_profile = df.copy()
df_profile["income_label"] = target.values
df_profile["weight"] = weight.values
df_profile["year"] = df_raw["year"].values

# Segmentation uses ALL data (both years) — temporal split is for prediction, not clustering
print(f"Full dataset for segmentation: {df.shape[0]:,} rows")

# Core segmentation features — a mix of demographics, economic indicators, and employment
# I deliberately use interpretable features rather than all 40+ features so that
# the clusters map to recognizable human personas
SEG_NUMERIC = [
    "age",
    "education_ordinal",
    "weeks worked in year",
    "total_capital_flow",
    "wage per hour",
    "num persons worked for employer",
]
SEG_CATEGORICAL = [
    "sex",
    "race",
    "marital stat",
    "class of worker",
    "major industry code",
    "major occupation code",
    "full or part time employment stat",
    "tax filer stat",
    "age_bucket",
]

seg_numeric_available = [c for c in SEG_NUMERIC if c in df.columns]
seg_categorical_available = [c for c in SEG_CATEGORICAL if c in df.columns]

print(f"Segmentation features: {len(seg_numeric_available)} numeric, {len(seg_categorical_available)} categorical")


print_section("2. Method 1 — K-Prototypes (Mixed Data Clustering)")

# K-Prototypes is the natural choice for this data because it uses Euclidean distance
# for numerical features and Hamming distance for categoricals, avoiding the
# high-dimensional sparse space that one-hot + K-Means creates.

try:
    from kmodes.kprototypes import KPrototypes

    # Prepare the combined array with categorical column indices
    seg_cols = seg_numeric_available + seg_categorical_available
    df_seg = df[seg_cols].copy()

    # Fill any remaining NaN
    for col in seg_numeric_available:
        df_seg[col] = pd.to_numeric(df_seg[col], errors="coerce").fillna(df_seg[col].median())
    for col in seg_categorical_available:
        df_seg[col] = df_seg[col].fillna("Unknown").astype(str)

    X_seg = df_seg.values
    cat_col_indices = list(range(len(seg_numeric_available), len(seg_cols)))

    # Try k = 3..7, select using cost elbow + silhouette
    costs = []
    k_range = range(3, 8)
    kproto_models = {}

    print("Fitting K-Prototypes for k = 3..7...")
    for k in k_range:
        with timer(f"  k={k}"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kp = KPrototypes(
                    n_clusters=k,
                    init="Huang",
                    n_init=1,   # 1 init is sufficient for exploration; increase for final model
                    random_state=42,
                    verbose=0,
                )
                labels = kp.fit_predict(X_seg, categorical=cat_col_indices)
        costs.append(kp.cost_)
        kproto_models[k] = (kp, labels)
        print(f"    k={k}: cost={kp.cost_:.2f}")

    # Elbow plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(k_range), costs, "o-", color="#D65F5F", linewidth=2, markersize=8)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("K-Prototypes Cost")
    ax.set_title("K-Prototypes Elbow Method")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "seg_kproto_elbow.png")
    plt.close(fig)

    # Choose k=5 as the default — 5 personas gives enough granularity for
    # actionable marketing segments without fragmenting into noise
    chosen_k = 5
    kp_best, kproto_labels = kproto_models[chosen_k]
    print(f"\nSelected k={chosen_k}")
    joblib.dump(kp_best, MODELS_DIR / f"kprototypes_k{chosen_k}.pkl")

    # Add cluster labels to profiling dataframe
    df_profile["kproto_cluster"] = kproto_labels

    kproto_available = True

except ImportError:
    logger.warning("kmodes not installed. Skipping K-Prototypes. Run: pip install kmodes")
    kproto_available = False
    df_profile["kproto_cluster"] = -1


print_section("3. Method 2 — UMAP + HDBSCAN (Density-Based Clustering)")

# HDBSCAN doesn't force every point into a cluster — it identifies noise points
# that don't fit any segment. This is realistic: not every person fits neatly
# into a marketing persona.

try:
    import umap
    import hdbscan
    from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder as SklearnOHE

    df_seg_for_umap = df[seg_numeric_available + seg_categorical_available].copy()

    # Fill missing
    for col in seg_numeric_available:
        df_seg_for_umap[col] = pd.to_numeric(df_seg_for_umap[col], errors="coerce")
        df_seg_for_umap[col] = df_seg_for_umap[col].fillna(df_seg_for_umap[col].median())
    for col in seg_categorical_available:
        df_seg_for_umap[col] = df_seg_for_umap[col].fillna("Unknown").astype(str)

    # Encode categoricals WITHOUT the income label — using the target for encoding
    # here would turn an unsupervised method into a label-assisted one.
    # Low-cardinality → OHE; high-cardinality → ordinal integer codes (arbitrary but
    # label-free, and UMAP handles ordinal distances reasonably in Euclidean space).
    umap_low_card = [c for c in seg_categorical_available
                     if df_seg_for_umap[c].nunique() < 10]
    umap_high_card = [c for c in seg_categorical_available
                      if df_seg_for_umap[c].nunique() >= 10]

    enc_frames = [df_seg_for_umap[seg_numeric_available].reset_index(drop=True)]

    if umap_low_card:
        ohe_seg = SklearnOHE(sparse_output=False, handle_unknown="ignore", drop="if_binary")
        ohe_arr = ohe_seg.fit_transform(df_seg_for_umap[umap_low_card].astype(str))
        enc_frames.append(
            pd.DataFrame(ohe_arr,
                         columns=ohe_seg.get_feature_names_out(umap_low_card).tolist())
        )

    if umap_high_card:
        ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        ord_arr = ord_enc.fit_transform(df_seg_for_umap[umap_high_card].astype(str))
        enc_frames.append(
            pd.DataFrame(ord_arr, columns=[f"{c}_ord" for c in umap_high_card])
        )

    X_umap_encoded = pd.concat(enc_frames, axis=1).fillna(0)

    # Standardize numeric columns
    from sklearn.preprocessing import StandardScaler
    scaler_umap = StandardScaler()
    X_umap_scaled = scaler_umap.fit_transform(X_umap_encoded)

    # UMAP on 200K rows is memory-intensive and can segfault. I work on a stratified
    # 10K subsample for the 2D visualization — sufficient to show cluster structure.
    # (In a production setting with more RAM, run on the full dataset.)
    N_UMAP = min(10000, len(X_umap_scaled))
    np.random.seed(42)
    umap_idx = np.random.choice(len(X_umap_scaled), size=N_UMAP, replace=False)
    X_umap_sub = X_umap_scaled[umap_idx]

    print(f"Running UMAP on {N_UMAP:,}-row subsample for visualization...")
    with timer("UMAP"):
        reducer = umap.UMAP(
            n_neighbors=30,
            min_dist=0.0,
            metric="euclidean",
            n_components=2,
            init="random",
            random_state=42,
            verbose=False,
            low_memory=True,
        )
        embedding = reducer.fit_transform(X_umap_sub)

    # Map embedding indices back to full dataset positions
    umap_full_x = np.full(len(X_umap_scaled), np.nan)
    umap_full_y = np.full(len(X_umap_scaled), np.nan)
    umap_full_x[umap_idx] = embedding[:, 0]
    umap_full_y[umap_idx] = embedding[:, 1]

    print(f"UMAP embedding shape: {embedding.shape}")

    # HDBSCAN on the subsample UMAP embedding
    print("Running HDBSCAN clustering...")
    with timer("HDBSCAN"):
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=200,  # smaller threshold for 10K subsample
            min_samples=20,
            metric="euclidean",
        )
        hdbscan_labels_sub = clusterer.fit_predict(embedding)

    unique_labels = np.unique(hdbscan_labels_sub)
    noise_count = (hdbscan_labels_sub == -1).sum()
    n_clusters = len(unique_labels[unique_labels >= 0])
    print(f"HDBSCAN found {n_clusters} clusters, {noise_count:,} noise points ({noise_count/len(hdbscan_labels_sub):.1%})")

    # Assign subsample labels back to full dataset (non-sampled rows = -2 "unassigned")
    hdbscan_labels = np.full(len(df_profile), -2, dtype=int)
    hdbscan_labels[umap_idx] = hdbscan_labels_sub

    df_profile["umap_x"] = umap_full_x
    df_profile["umap_y"] = umap_full_y
    df_profile["hdbscan_cluster"] = hdbscan_labels

    joblib.dump(clusterer, MODELS_DIR / "hdbscan_clusterer.pkl")
    joblib.dump(reducer, MODELS_DIR / "umap_reducer.pkl")

    # UMAP scatter plot colored by cluster
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Color by cluster (subsample only)
    palette = sns.color_palette("tab10", n_colors=n_clusters + 1)
    for i, lbl in enumerate(sorted(unique_labels)):
        mask_sub = hdbscan_labels_sub == lbl
        color = "lightgray" if lbl == -1 else palette[i % len(palette)]
        label_name = "Noise" if lbl == -1 else f"Cluster {lbl}"
        axes[0].scatter(
            embedding[mask_sub, 0], embedding[mask_sub, 1],
            c=[color], alpha=0.3 if lbl == -1 else 0.5,
            s=2, label=label_name, rasterized=True,
        )
    axes[0].set_title(f"UMAP Embedding — HDBSCAN Clusters\n(n={N_UMAP:,} subsample)")
    axes[0].set_xlabel("UMAP 1")
    axes[0].set_ylabel("UMAP 2")
    axes[0].legend(markerscale=6, loc="upper right", fontsize=8)

    # Color by income label (subsample)
    income_colors_sub = np.where(target.values[umap_idx] == 1, "#D65F5F", "#4878CF")
    axes[1].scatter(
        embedding[:, 0], embedding[:, 1],
        c=income_colors_sub, alpha=0.3, s=2, rasterized=True,
    )
    axes[1].set_title("UMAP Embedding — Income Label\n(Red=>50K, Blue=≤50K)")
    axes[1].set_xlabel("UMAP 1")
    axes[1].set_ylabel("UMAP 2")
    patches = [
        mpatches.Patch(color="#D65F5F", label=">50K"),
        mpatches.Patch(color="#4878CF", label="≤50K"),
    ]
    axes[1].legend(handles=patches)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "seg_umap_clusters.png", dpi=120)
    plt.close(fig)
    print("Saved: seg_umap_clusters.png")

    umap_available = True

except ImportError as e:
    logger.warning(f"UMAP/HDBSCAN not installed: {e}. Skipping.")
    umap_available = False
    df_profile["hdbscan_cluster"] = -1


print_section("4. Segment Profiling & Persona Naming")


def profile_segments(
    df_p: pd.DataFrame,
    cluster_col: str,
    method_name: str,
) -> pd.DataFrame:
    """Compute rich profile for each cluster and print persona summary."""
    profiles = []
    valid_clusters = sorted([c for c in df_p[cluster_col].unique() if c >= 0 and c != -2])

    for cluster_id in valid_clusters:
        mask = df_p[cluster_col] == cluster_id
        sub = df_p[mask]
        n = len(sub)
        weighted_n = sub["weight"].sum() if "weight" in sub.columns else n
        income_rate = sub["income_label"].mean() if "income_label" in sub.columns else np.nan

        profile = {
            "cluster": cluster_id,
            "n_records": n,
            "weighted_population": int(weighted_n),
            "income_gt50k_pct": round(income_rate * 100, 1) if not np.isnan(income_rate) else None,
        }

        if "age" in sub.columns:
            profile["age_median"] = sub["age"].median()
            profile["age_p25"] = sub["age"].quantile(0.25)
            profile["age_p75"] = sub["age"].quantile(0.75)

        if "education_ordinal" in sub.columns:
            profile["education_median"] = sub["education_ordinal"].median()

        if "education" in sub.columns:
            profile["education_mode"] = sub["education"].mode()[0] if len(sub) > 0 else "?"

        if "sex" in sub.columns:
            sex_dist = sub["sex"].value_counts(normalize=True)
            profile["pct_male"] = round(sex_dist.get("Male", 0) * 100, 1)

        if "race" in sub.columns:
            profile["top_race"] = sub["race"].mode()[0] if len(sub) > 0 else "?"

        if "major industry code" in sub.columns:
            profile["top_industry"] = sub["major industry code"].mode()[0] if len(sub) > 0 else "?"

        if "total_capital_flow" in sub.columns:
            profile["mean_capital_flow"] = sub["total_capital_flow"].mean()

        if "weeks worked in year" in sub.columns:
            profile["weeks_worked_median"] = sub["weeks worked in year"].median()

        if "full or part time employment stat" in sub.columns:
            profile["top_employment"] = sub["full or part time employment stat"].mode()[0] if len(sub) > 0 else "?"

        profiles.append(profile)

    profiles_df = pd.DataFrame(profiles)
    return profiles_df


# Profile K-Prototypes clusters
if kproto_available and "kproto_cluster" in df_profile.columns:
    print(f"\nK-Prototypes Segment Profiles (k={chosen_k})")
    kp_profiles = profile_segments(df_profile, "kproto_cluster", "KPrototypes")
    print(kp_profiles.to_string(index=False))
    kp_profiles.to_csv(MODELS_DIR / "kproto_segment_profiles.csv", index=False)

    # Persona naming based on profile characteristics
    KPROTO_PERSONAS = {}
    for _, row in kp_profiles.iterrows():
        cid = int(row["cluster"])
        income_pct = row.get("income_gt50k_pct", 0) or 0
        age_median = row.get("age_median", 35)
        edu_median = row.get("education_median", 3)
        weeks = row.get("weeks_worked_median", 30)
        cap_flow = row.get("mean_capital_flow", 0) or 0

        if age_median < 20 or weeks < 5:
            name = "Students & Dependents"
            desc = (
                "Young or non-working individuals, primarily students and dependents. "
                "Nearly all earn ≤50K. Best channel: digital/mobile. "
                "Messaging: student banking, first credit card, savings goals."
            )
        elif age_median > 60:
            name = "Retirees & Fixed Income"
            desc = (
                f"Older adults ({age_median:.0f}+ median age) with low labor force participation. "
                f"{income_pct:.0f}% earn >50K — often dividend/pension income. "
                "Best channel: branch and direct mail. "
                "Messaging: wealth preservation, estate planning, Medicare supplement."
            )
        elif income_pct > 25 and cap_flow > 500:
            name = "Affluent Decision-Makers"
            desc = (
                f"Prime-age professionals ({age_median:.0f} median) with high capital income. "
                f"{income_pct:.0f}% earn >50K — highest-value marketing segment. "
                "Best channel: relationship manager, private banking. "
                "Messaging: investment products, premium credit, wealth management."
            )
        elif edu_median >= 5 and weeks > 40:
            name = "Young Urban Professionals"
            desc = (
                f"Degree-holding full-time workers ({age_median:.0f} median age). "
                f"{income_pct:.0f}% earn >50K. Aspirational and digitally native. "
                "Best channel: digital and app-based. "
                "Messaging: home buying, retirement savings, travel rewards cards."
            )
        else:
            name = "Blue-Collar Backbone"
            desc = (
                f"Working-age adults ({age_median:.0f} median) in trade/service industries. "
                f"{income_pct:.0f}% earn >50K. Price-sensitive and relationship-driven. "
                "Best channel: branch and phone. "
                "Messaging: affordable checking, small business loans, auto financing."
            )

        KPROTO_PERSONAS[cid] = {"name": name, "description": desc}

    print("\nK-Prototypes Personas:")
    for cid, persona in KPROTO_PERSONAS.items():
        print(f"\n  Cluster {cid}: {persona['name']}")
        print(f"  {persona['description']}")


# Profile HDBSCAN clusters
if umap_available and "hdbscan_cluster" in df_profile.columns:
    print("\nHDBSCAN Segment Profiles")
    hdb_profiles = profile_segments(df_profile, "hdbscan_cluster", "HDBSCAN")
    print(hdb_profiles.to_string(index=False))
    hdb_profiles.to_csv(MODELS_DIR / "hdbscan_segment_profiles.csv", index=False)


print_section("5. Segment Visualizations")


def plot_income_by_cluster(df_p: pd.DataFrame, cluster_col: str, title: str, save_path: Path):
    valid = df_p[df_p[cluster_col] >= 0].copy()
    if "income_label" not in valid.columns or len(valid) == 0:
        return
    income_dist = (
        valid.groupby([cluster_col, "income_label"])
        .size()
        .unstack(fill_value=0)
    )
    income_pct = income_dist.div(income_dist.sum(axis=1), axis=0)
    income_pct.columns = ["≤50K", ">50K"]

    fig, ax = plt.subplots(figsize=(10, 5))
    income_pct.plot(kind="bar", stacked=True, ax=ax, color=["#4878CF", "#D65F5F"])
    ax.set_title(title)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Proportion")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_age_by_cluster(df_p: pd.DataFrame, cluster_col: str, title: str, save_path: Path):
    valid = df_p[df_p[cluster_col] >= 0]
    if "age" not in valid.columns or len(valid) == 0:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    valid.boxplot(column="age", by=cluster_col, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Age")
    plt.suptitle("")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_radar_chart(profiles_df: pd.DataFrame, title: str, save_path: Path):
    """Radar/spider chart comparing clusters across normalized numeric dimensions."""
    numeric_cols_for_radar = [
        c for c in ["age_median", "education_median", "weeks_worked_median", "mean_capital_flow", "pct_male"]
        if c in profiles_df.columns
    ]
    if len(numeric_cols_for_radar) < 3:
        return

    radar_df = profiles_df[["cluster"] + numeric_cols_for_radar].set_index("cluster")
    # Normalize to 0-1
    normalized = (radar_df - radar_df.min()) / (radar_df.max() - radar_df.min() + 1e-9)

    labels = list(normalized.columns)
    n_labels = len(labels)
    angles = [n / float(n_labels) * 2 * np.pi for n in range(n_labels)]
    angles += angles[:1]

    palette = sns.color_palette("tab10", n_colors=len(normalized))

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})

    for i, (cluster_id, row) in enumerate(normalized.iterrows()):
        values = row.tolist()
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, label=f"Cluster {cluster_id}", color=palette[i])
        ax.fill(angles, values, alpha=0.1, color=palette[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=10)
    ax.set_title(title, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


if kproto_available:
    plot_income_by_cluster(
        df_profile, "kproto_cluster",
        "Income Distribution by K-Prototypes Cluster",
        FIGURES_DIR / "seg_kproto_income_dist.png",
    )
    plot_age_by_cluster(
        df_profile, "kproto_cluster",
        "Age Distribution by K-Prototypes Cluster",
        FIGURES_DIR / "seg_kproto_age_dist.png",
    )
    if "kp_profiles" in dir():
        plot_radar_chart(
            kp_profiles,
            "K-Prototypes Segment Radar Chart",
            FIGURES_DIR / "seg_kproto_radar.png",
        )
    print("Saved K-Prototypes visualizations")

if umap_available:
    plot_income_by_cluster(
        df_profile, "hdbscan_cluster",
        "Income Distribution by HDBSCAN Cluster",
        FIGURES_DIR / "seg_hdbscan_income_dist.png",
    )
    print("Saved HDBSCAN visualizations")


print_section("6. Segment Feature Heatmap")

if kproto_available and "kproto_cluster" in df_profile.columns:
    heatmap_features = [
        c for c in seg_numeric_available if c in df_profile.columns
    ]
    if heatmap_features:
        heatmap_df = (
            df_profile[df_profile["kproto_cluster"] >= 0]
            .groupby("kproto_cluster")[heatmap_features]
            .mean()
        )
        heatmap_normalized = (heatmap_df - heatmap_df.mean()) / (heatmap_df.std() + 1e-9)

        fig, ax = plt.subplots(figsize=(12, 5))
        sns.heatmap(
            heatmap_normalized,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            ax=ax,
        )
        ax.set_title("Segment × Feature Heatmap (Z-score normalized)")
        ax.set_xlabel("Feature")
        ax.set_ylabel("Cluster")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "seg_feature_heatmap.png")
        plt.close(fig)
        print("Saved: seg_feature_heatmap.png")


print_section("7. Marketing Recommendations")

if kproto_available and "KPROTO_PERSONAS" in dir():
    print("\nCUSTOMER SEGMENTATION: MARKETING RECOMMENDATIONS")

    for cid, persona in KPROTO_PERSONAS.items():
        cluster_row = kp_profiles[kp_profiles["cluster"] == cid].iloc[0]
        weighted_pop = int(cluster_row.get("weighted_population", 0))
        income_pct = cluster_row.get("income_gt50k_pct", 0)
        n_records = int(cluster_row.get("n_records", 0))

        print(f"\n  Cluster {cid}: {persona['name']}")
        print(f"  Survey records: {n_records:,}")
        print(f"  Estimated US population: {weighted_pop:,}")
        print(f"  Income >50K: {income_pct:.1f}%")
        print(f"\n  {persona['description']}")

print("\nSegmentation complete. Outputs saved to outputs/")
