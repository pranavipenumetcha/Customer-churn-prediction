"""Descriptive churn analytics shared by the EDA notebook and the dashboard.

These functions only *describe* the data (counts and churn rates per group).
They are not used to train the model.
"""

from __future__ import annotations

import pandas as pd

from src.utils import TARGET_COLUMN

# Tenure buckets in months. Labels are ordered from newest to longest-standing.
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]


def add_tenure_group(
    df: pd.DataFrame,
    bins: list[int] = TENURE_BINS,
    labels: list[str] = TENURE_LABELS,
) -> pd.DataFrame:
    """Return a copy of `df` with an ordered categorical `tenure_group` column."""
    df = df.copy()
    df["tenure_group"] = pd.cut(df["tenure"], bins=bins, labels=labels)
    return df


def churn_flag(df: pd.DataFrame) -> pd.Series:
    """1 if the customer churned, else 0. Accepts 'Yes'/'No' or already-binary targets."""
    target = df[TARGET_COLUMN]
    if pd.api.types.is_numeric_dtype(target):
        return target.astype(int)
    return (target.astype(str).str.strip() == "Yes").astype(int)


def churn_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Customers, churned customers and churn rate (%) for each value of `column`.

    Sorted by churn rate, highest first, except for ordered categoricals
    (such as `tenure_group`), which keep their natural order.
    """
    flags = churn_flag(df)
    grouped = flags.groupby(df[column], observed=True)
    table = pd.DataFrame(
        {
            "customers": grouped.size(),
            "churned": grouped.sum(),
        }
    )
    table["churn_rate_pct"] = (table["churned"] / table["customers"] * 100).round(1)

    is_ordered = isinstance(df[column].dtype, pd.CategoricalDtype) and df[column].cat.ordered
    if not is_ordered:
        table = table.sort_values("churn_rate_pct", ascending=False)
    return table
