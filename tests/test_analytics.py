"""Tests for the descriptive churn analytics helpers."""

import pandas as pd

from src.analytics import add_tenure_group, churn_rate_by


def test_add_tenure_group_assigns_expected_buckets():
    df = pd.DataFrame({"tenure": [0, 12, 13, 24, 25, 48, 49, 72]})
    groups = add_tenure_group(df)["tenure_group"].astype(str).tolist()
    assert groups == [
        "0-12 months", "0-12 months", "13-24 months", "13-24 months",
        "25-48 months", "25-48 months", "49-72 months", "49-72 months",
    ]


def test_churn_rate_by_computes_counts_and_rates():
    df = pd.DataFrame(
        {
            "Contract": ["Month-to-month"] * 4 + ["Two year"] * 2,
            "Churn": ["Yes", "Yes", "No", "No", "No", "No"],
        }
    )
    table = churn_rate_by(df, "Contract")
    assert table.loc["Month-to-month", "customers"] == 4
    assert table.loc["Month-to-month", "churned"] == 2
    assert table.loc["Month-to-month", "churn_rate_pct"] == 50.0
    assert table.loc["Two year", "churn_rate_pct"] == 0.0
    assert table.index[0] == "Month-to-month"  # sorted highest churn first


def test_churn_rate_by_keeps_tenure_order():
    df = add_tenure_group(pd.DataFrame({"tenure": [60, 1, 30], "Churn": ["No", "Yes", "No"]}))
    table = churn_rate_by(df, "tenure_group")
    assert list(table.index.astype(str)) == ["0-12 months", "25-48 months", "49-72 months"]
