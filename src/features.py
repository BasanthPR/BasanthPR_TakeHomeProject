"""
Feature engineering and categorical encoding for Census Income KDD.
All encoders are fit on training data only.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder

logger = logging.getLogger(__name__)

# Education levels mapped to an ordinal scale.
# Ordinal encoding preserves the natural ordering that one-hot would destroy —
# a Bachelor's is genuinely "more" than a high school diploma, and trees use this directly.
EDUCATION_ORDINAL_MAP: Dict[str, int] = {
    "Children": 0,
    "Less than 1st grade": 1,
    "1st 2nd 3rd or 4th grade": 1,
    "5th or 6th grade": 1,
    "7th and 8th grade": 1,
    "9th grade": 1,
    "10th grade": 2,
    "11th grade": 2,
    "12th grade no diploma": 2,
    "High school graduate": 2,
    "Some college but no degree": 3,
    "Associates degree-occup /vocational": 4,
    "Associates degree-academic program": 4,
    "Bachelors degree(BA AB BS)": 5,
    "Masters degree(MA MS MEng MEd MSW MBA)": 6,
    "Prof school degree (MD DDS DVM LLB JD)": 7,
    "Doctorate degree(PhD EdD)": 7,
}

AGE_BUCKET_BINS = [0, 14, 24, 34, 44, 54, 64, 120]
AGE_BUCKET_LABELS = [
    "child",
    "young_adult",
    "early_career",
    "mid_career",
    "peak_career",
    "pre_retirement",
    "retired",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add age bucket, education ordinal, investment income flag, capital flow, and work indicators."""
    df = df.copy()

    if "age" in df.columns:
        df["age_bucket"] = pd.cut(
            df["age"],
            bins=AGE_BUCKET_BINS,
            labels=AGE_BUCKET_LABELS,
            right=True,
        ).astype(str)

    if "education" in df.columns:
        df["education_ordinal"] = df["education"].map(EDUCATION_ORDINAL_MAP)
        unmapped = df["education_ordinal"].isna().sum()
        if unmapped > 0:
            logger.warning(f"  {unmapped} education values not in ordinal map — defaulting to 0")
            df["education_ordinal"] = df["education_ordinal"].fillna(0).astype(int)
        else:
            df["education_ordinal"] = df["education_ordinal"].astype(int)

    cap_gains = df.get("capital gains", pd.Series(0, index=df.index))
    dividends  = df.get("dividends from stocks", pd.Series(0, index=df.index))
    cap_losses = df.get("capital losses", pd.Series(0, index=df.index))

    # Binary flag — presence of any investment income matters more than the amount
    # since the vast majority of records show zero
    df["has_investment_income"] = ((cap_gains + dividends) > 0).astype(int)
    df["total_capital_flow"]    = cap_gains - cap_losses + dividends

    if "weeks worked in year" in df.columns:
        df["is_working"] = (df["weeks worked in year"] > 0).astype(int)

    if "citizenship" in df.columns:
        df["is_citizen_binary"] = df["citizenship"].str.contains(
            "Native|naturalization", case=False, na=False
        ).astype(int)

    # wage per hour is 0 for salaried workers in this dataset, so the flag
    # cleanly separates hourly from salaried without the noisy raw value
    if "wage per hour" in df.columns:
        df["wage_nonzero"] = (df["wage per hour"] > 0).astype(int)

    logger.info(
        "Engineered features: age_bucket, education_ordinal, has_investment_income, "
        "total_capital_flow, is_working, is_citizen_binary, wage_nonzero"
    )
    return df


class CategoricalEncoder:
    """
    Encoder for categorical columns.
    Low-cardinality (< 10 unique): one-hot.
    High-cardinality (>= 10 unique): target encoding with Bayesian smoothing,
    which pulls rare categories toward the global mean to avoid overfitting.
    """

    SMOOTHING_ALPHA = 10

    def __init__(self, high_cardinality_threshold: int = 10):
        self.high_cardinality_threshold = high_cardinality_threshold
        self.low_card_cols: List[str]       = []
        self.high_card_cols: List[str]      = []
        self.ohe: Optional[OneHotEncoder]   = None
        self.ohe_feature_names: List[str]   = []
        self.target_encoding_map: Dict[str, Dict] = {}
        self.global_mean_: float            = 0.0
        self.is_fitted                      = False

    def fit(
        self,
        df: pd.DataFrame,
        target: pd.Series,
        categorical_cols: List[str],
    ) -> "CategoricalEncoder":
        """Fit on training data only — never call with validation or test data."""
        available = [c for c in categorical_cols if c in df.columns]

        self.global_mean_ = target.mean()

        self.low_card_cols = [
            c for c in available if df[c].nunique() < self.high_cardinality_threshold
        ]
        self.high_card_cols = [
            c for c in available if df[c].nunique() >= self.high_cardinality_threshold
        ]

        logger.info(
            f"Encoding: {len(self.low_card_cols)} one-hot, "
            f"{len(self.high_card_cols)} target-encoded"
        )

        if self.low_card_cols:
            self.ohe = OneHotEncoder(
                sparse_output=False,
                handle_unknown="ignore",
                drop="if_binary",
            )
            self.ohe.fit(df[self.low_card_cols].astype(str))
            self.ohe_feature_names = self.ohe.get_feature_names_out(self.low_card_cols).tolist()

        for col in self.high_card_cols:
            stats = target.groupby(df[col]).agg(["sum", "count"])
            smoothed = (stats["sum"] + self.SMOOTHING_ALPHA * self.global_mean_) / (
                stats["count"] + self.SMOOTHING_ALPHA
            )
            self.target_encoding_map[col] = smoothed.to_dict()

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform using fitted encoders. Unseen categories default to global mean."""
        if not self.is_fitted:
            raise RuntimeError("CategoricalEncoder must be fitted before transform")

        df = df.copy()
        result_frames = [df.drop(columns=self.low_card_cols + self.high_card_cols, errors="ignore")]

        if self.low_card_cols and self.ohe is not None:
            ohe_array = self.ohe.transform(df[self.low_card_cols].astype(str))
            ohe_df = pd.DataFrame(
                ohe_array,
                columns=self.ohe_feature_names,
                index=df.index,
            )
            result_frames.append(ohe_df)

        for col in self.high_card_cols:
            encoded = df[col].map(self.target_encoding_map[col]).fillna(self.global_mean_)
            result_frames.append(encoded.rename(f"{col}_target_enc"))

        return pd.concat(result_frames, axis=1)

    def fit_transform(
        self,
        df: pd.DataFrame,
        target: pd.Series,
        categorical_cols: List[str],
    ) -> pd.DataFrame:
        return self.fit(df, target, categorical_cols).transform(df)


def standardize(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    continuous_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Standardize continuous columns using training set statistics only.
    Tree models don't need this, but logistic regression and distance-based
    methods (UMAP, k-prototypes) do.
    """
    available = [c for c in continuous_cols if c in X_train.columns]
    if not available:
        return X_train, X_test, StandardScaler()

    scaler  = StandardScaler()
    X_train = X_train.copy()
    X_test  = X_test.copy()

    X_train[available] = scaler.fit_transform(X_train[available])
    X_test[available]  = scaler.transform(X_test[available])

    return X_train, X_test, scaler
