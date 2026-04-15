"""
Loading, cleaning, missing value handling, and temporal split for Census Income KDD.
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Column type definitions

# Truly continuous numeric measures
CONTINUOUS_COLUMNS: List[str] = [
    "age",
    "wage per hour",
    "capital gains",
    "capital losses",
    "dividends from stocks",
    "weeks worked in year",
    "num persons worked for employer",
]

# Integer codes for occupation and industry — not ordinal, must be treated as categorical
NUMERIC_CODED_CATEGORICAL_COLUMNS: List[str] = [
    "detailed industry recode",
    "detailed occupation recode",
]

NON_FEATURE_COLUMNS: List[str] = ["weight", "year", "label"]


def load_data(data_path: Path, columns_path: Path) -> pd.DataFrame:
    column_names = columns_path.read_text().strip().split("\n")
    column_names = [col.strip() for col in column_names]

    logger.info(f"Loading data from {data_path} ({len(column_names)} columns expected)")

    df = pd.read_csv(
        data_path,
        header=None,
        names=column_names,
        skipinitialspace=True,
        na_values=["?"],
    )

    logger.info(f"Loaded {len(df):,} rows x {df.shape[1]} columns")
    return df


def trim_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace from all string columns."""
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    return df


def split_off_weight(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Removing the CPS sampling weight from the feature set and return it separately.
    Weight is not a predictor — it's passed as sample_weight during training.
    """
    if "weight" not in df.columns:
        raise ValueError("Expected 'weight' column — check column file alignment")

    weight = df["weight"].copy()
    df = df.drop(columns=["weight"])
    logger.info(
        f"Separated sampling weights: min={weight.min():.1f}, max={weight.max():.1f}, "
        f"mean={weight.mean():.1f}"
    )
    return df, weight


def binarize_label(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Encode target: '50000+.' to 1, '- 50000.' to 0. Drops rows with unrecognized labels."""
    if "label" not in df.columns:
        raise ValueError("Expected 'label' column")

    target = df["label"].map({"50000+.": 1, "- 50000.": 0})
    missing_labels = target.isna().sum()
    if missing_labels > 0:
        logger.warning(f"{missing_labels} rows had unexpected label values — dropping them")
        mask = target.notna()
        df = df[mask].copy()
        target = target[mask]

    target = target.astype(int)
    df = df.drop(columns=["label"])
    pos_rate = target.mean()
    logger.info(f"Target encoded: {target.sum():,} positive ({pos_rate:.1%}), {(1-pos_rate):.1%} negative")
    return df, target


def column_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Classifying columns into continuous, coded_categorical, and categorical buckets."""
    available_cols = [c for c in df.columns if c not in ["year"]]

    continuous       = [c for c in CONTINUOUS_COLUMNS if c in available_cols]
    coded_categorical = [c for c in NUMERIC_CODED_CATEGORICAL_COLUMNS if c in available_cols]
    categorical      = [
        c for c in available_cols
        if c not in continuous and c not in coded_categorical
    ]

    col_types = {
        "continuous": continuous,
        "coded_categorical": coded_categorical,
        "categorical": categorical,
    }

    logger.info(
        f"Column types — continuous: {len(continuous)}, "
        f"coded_categorical: {len(coded_categorical)}, "
        f"categorical: {len(categorical)}"
    )
    return col_types


def fill_missing(
    df: pd.DataFrame, col_types: Dict[str, List[str]]
) -> pd.DataFrame:
    """
    Imputing missing values by type.
    Categoricals: NaN becomes 'Missing' — missingness is its own signal here.
    Continuous: add a binary indicator column, then fill with median.
    """
    df = df.copy()

    for col in col_types.get("coded_categorical", []):
        if col in df.columns:
            df[col] = df[col].astype(str).replace("nan", "Missing")

    for col in col_types.get("categorical", []):
        if col in df.columns and df[col].isna().any():
            missing_count = df[col].isna().sum()
            df[col] = df[col].fillna("Missing")
            logger.debug(f"  {col}: {missing_count} NaN filled with 'Missing'")

    new_indicators = []
    for col in col_types.get("continuous", []):
        if col in df.columns and df[col].isna().any():
            indicator_name = col.replace(" ", "_") + "_missing"
            df[indicator_name] = df[col].isna().astype(int)
            new_indicators.append(indicator_name)
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.debug(f"  {col}: indicator created, filled with median {median_val:.2f}")

    if new_indicators:
        logger.info(f"Created {len(new_indicators)} missing indicators: {new_indicators}")

    return df


def split_by_year(
    df: pd.DataFrame,
    target: pd.Series,
    weights: pd.Series,
    year_col: str = "year",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Splitting into train (year=94) and test (year=95) sets.
    Year is dropped after splitting — it is a time index, not a feature.
    """
    if year_col not in df.columns:
        raise ValueError(f"Expected '{year_col}' column for temporal splitting")

    train_mask = df[year_col] == 94
    test_mask  = df[year_col] == 95

    logger.info(
        f"Temporal split: {train_mask.sum():,} train (1994), {test_mask.sum():,} test (1995)"
    )

    X_train = df[train_mask].drop(columns=[year_col])
    X_test  = df[test_mask].drop(columns=[year_col])
    y_train = target[train_mask]
    y_test  = target[test_mask]
    w_train = weights[train_mask]
    w_test  = weights[test_mask]

    X_train = X_train.reset_index(drop=True)
    X_test  = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test  = y_test.reset_index(drop=True)
    w_train = w_train.reset_index(drop=True)
    w_test  = w_test.reset_index(drop=True)

    logger.info(
        f"  Train positive rate: {y_train.mean():.1%}, "
        f"Test positive rate: {y_test.mean():.1%}"
    )

    return X_train, X_test, y_train, y_test, w_train, w_test


def prep(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, Dict[str, List[str]]]:
    df = trim_strings(df)
    df, weight = split_off_weight(df)
    df, target = binarize_label(df)
    col_types  = column_types(df)
    return df, weight, target, col_types


if __name__ == "__main__":
    data_dir = Path(__file__).parent.parent

    df_raw = load_data(
        data_dir / "census-bureau.data",
        data_dir / "census-bureau.columns",
    )
    df, weight, target, col_types = prep(df_raw)
    df_clean = fill_missing(df, col_types)
    print(df_clean.head(3))
    print(f"\nColumn types: {col_types}")
