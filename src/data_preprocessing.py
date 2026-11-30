"""Data loading, cleaning and data-quality helpers.

Phase 1 scope: everything here is *row-level, deterministic* cleaning that
does not learn anything from the data (no means, no medians, no encoders).
That makes it safe to apply before the train/test split without leaking
information. Statistical preprocessing (imputation, scaling, one-hot
encoding) is added in Phase 3 inside a scikit-learn Pipeline that is fitted on
the training set only.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils import EXPECTED_COLUMNS, ID_COLUMN, RAW_DATA_PATH, TARGET_COLUMN

DOWNLOAD_HELP = (
    "Dataset not found at '{path}'.\n"
    "Download 'WA_Fn-UseC_-Telco-Customer-Churn.csv' from "
    "https://www.kaggle.com/datasets/blastchar/telco-customer-churn "
    "(or run `python -m src.download_data`) and place it in data/raw/."
)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_raw_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco CSV and check that the expected columns are present.

    Raises:
        FileNotFoundError: if the CSV is missing (with download instructions).
        ValueError: if required columns are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(DOWNLOAD_HELP.format(path=path))

    df = pd.read_csv(path)

    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Raw data is missing expected columns: {missing}")
    return df


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def find_non_numeric_values(series: pd.Series) -> pd.Series:
    """Return the entries of `series` that cannot be parsed as numbers.

    Useful for investigating *why* a numeric-looking column was read as text.
    """
    converted = pd.to_numeric(series, errors="coerce")
    return series[converted.isna() & series.notna()]


def clean_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """Convert TotalCharges to float and fill blanks for brand-new customers.

    In the raw file TotalCharges is text because 11 rows contain a single
    space instead of a number. Every one of those rows has tenure == 0, i.e.
    the customer has just joined and has not been billed yet, so a total of
    0.0 is the value the business would actually record. This is a
    deterministic, row-level rule (it uses no dataset statistics), so it does
    not cause data leakage.

    Any *other* unparseable values are left as NaN so that the model
    pipeline's imputer (fitted on training data only) handles them.
    """
    df = df.copy()
    # errors="coerce" turns blanks / unparseable text into NaN instead of failing.
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    new_customer_blank = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[new_customer_blank, "TotalCharges"] = 0.0
    return df


def encode_target(series: pd.Series) -> pd.Series:
    """Map the Churn labels to integers: 'No' -> 0, 'Yes' -> 1.

    Raises ValueError on any label other than 'Yes'/'No' so that bad target
    values are never silently turned into NaN.
    """
    mapping = {"No": 0, "Yes": 1}
    cleaned = series.astype(str).str.strip()
    unexpected = sorted(set(cleaned.unique()) - set(mapping))
    if unexpected:
        raise ValueError(f"Unexpected target values in '{series.name}': {unexpected}")
    return cleaned.map(mapping).astype(int)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all deterministic cleaning steps to a raw DataFrame.

    Steps:
        1. Strip stray whitespace from text columns.
        2. Convert TotalCharges to numeric (see `clean_total_charges`).
    Rows are never dropped here; the target labels are not modified.
    """
    df = df.copy()
    for col in get_text_columns(df):
        df[col] = df[col].str.strip()
    df = clean_total_charges(df)
    return df


# ---------------------------------------------------------------------------
# Column typing
# ---------------------------------------------------------------------------
def get_text_columns(df: pd.DataFrame) -> list[str]:
    """Columns stored as text (works with both pandas 2.x and 3.x dtypes)."""
    return [col for col in df.columns if not pd.api.types.is_numeric_dtype(df[col])]


def get_feature_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split model features into numerical and categorical lists.

    The ID and target columns are excluded because neither is a model input.
    Run this on *cleaned* data so TotalCharges is already numeric.
    """
    feature_cols = [c for c in df.columns if c not in (ID_COLUMN, TARGET_COLUMN)]
    numerical = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in feature_cols if c not in numerical]
    return numerical, categorical


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
def data_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, missing count/percent, unique count, examples."""
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
            "n_unique": df.nunique(),
            "example_values": [
                ", ".join(map(str, df[c].dropna().unique()[:4])) for c in df.columns
            ],
        }
    )
    summary.index.name = "column"
    return summary
