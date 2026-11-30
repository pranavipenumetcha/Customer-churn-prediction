"""Phase 1 tests: data loading, cleaning and target encoding.

Most tests use a tiny in-memory sample so they run without the real dataset.
The last test runs against the real CSV and is skipped if it is not present.
"""

import pandas as pd
import pytest

from src.data_preprocessing import (
    clean_data,
    encode_target,
    find_non_numeric_values,
    get_feature_types,
    load_raw_data,
)
from src.utils import EXPECTED_COLUMNS, RAW_DATA_PATH


def make_sample() -> pd.DataFrame:
    """Three customers in raw format; the last one is new with a blank TotalCharges."""
    rows = [
        ["0001-A", "Female", 0, "Yes", "No", 12, "Yes", "No", "DSL", "No", "Yes", "No",
         "No", "No", "No", "Month-to-month", "Yes", "Electronic check", 50.0, "600.0", "Yes"],
        ["0002-B", "Male", 1, "No", "No", 40, "Yes", "Yes", "Fiber optic", "Yes", "No", "Yes",
         "Yes", "Yes", "No", "One year", "No", "Mailed check", 90.5, "3620.0", "No"],
        ["0003-C", "Male", 0, "Yes", "Yes", 0, "No", "No phone service", "DSL", "No", "No",
         "No", "No", "No", "No", "Two year", "No", "Mailed check", 25.0, " ", "No"],
    ]
    return pd.DataFrame(rows, columns=EXPECTED_COLUMNS)


def test_load_raw_data_reads_csv(tmp_path):
    csv_path = tmp_path / "sample.csv"
    make_sample().to_csv(csv_path, index=False)
    df = load_raw_data(csv_path)
    assert df.shape == (3, 21)


def test_load_raw_data_missing_file_gives_instructions(tmp_path):
    with pytest.raises(FileNotFoundError, match="kaggle"):
        load_raw_data(tmp_path / "does_not_exist.csv")


def test_load_raw_data_rejects_missing_columns(tmp_path):
    csv_path = tmp_path / "bad.csv"
    make_sample().drop(columns=["Contract"]).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="Contract"):
        load_raw_data(csv_path)


def test_total_charges_converted_and_new_customer_filled_with_zero():
    raw = make_sample()
    assert find_non_numeric_values(raw["TotalCharges"]).tolist() == [" "]

    cleaned = clean_data(raw)
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned.loc[2, "TotalCharges"] == 0.0  # tenure 0 -> nothing billed yet
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert len(cleaned) == len(raw)  # no rows dropped


def test_blank_total_charges_with_positive_tenure_stays_missing():
    raw = make_sample()
    raw.loc[0, "TotalCharges"] = " "  # tenure is 12, so 0.0 would be wrong
    cleaned = clean_data(raw)
    assert pd.isna(cleaned.loc[0, "TotalCharges"])  # left for the imputer


def test_encode_target_maps_yes_no():
    encoded = encode_target(pd.Series(["No", "Yes", " Yes "], name="Churn"))
    assert encoded.tolist() == [0, 1, 1]


def test_encode_target_rejects_unexpected_labels():
    with pytest.raises(ValueError, match="Maybe"):
        encode_target(pd.Series(["Yes", "Maybe"], name="Churn"))


def test_feature_types_exclude_id_and_target():
    numerical, categorical = get_feature_types(clean_data(make_sample()))
    assert set(numerical) == {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"}
    assert "customerID" not in numerical + categorical
    assert "Churn" not in numerical + categorical
    assert len(categorical) == 15


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="raw dataset not downloaded")
def test_real_dataset_shape_and_cleaning():
    df = clean_data(load_raw_data())
    assert df.shape == (7043, 21)
    assert df["TotalCharges"].isna().sum() == 0
    assert set(df["Churn"].unique()) == {"Yes", "No"}


# ---------------------------------------------------------------------------
# Preprocessing pipeline (Phase 3)
# ---------------------------------------------------------------------------
from src.train import build_preprocessor, prepare_features_and_target  # noqa: E402


def _fitted_preprocessor():
    X, _ = prepare_features_and_target(clean_data(make_sample()))
    numerical, categorical = get_feature_types(X)
    return build_preprocessor(numerical, categorical).fit(X), X


def test_prepare_features_drops_id_and_encodes_target():
    X, y = prepare_features_and_target(clean_data(make_sample()))
    assert "customerID" not in X.columns and "Churn" not in X.columns
    assert y.tolist() == [1, 0, 0]


def test_preprocessor_output_is_numeric_without_missing_values():
    preprocessor, X = _fitted_preprocessor()
    out = preprocessor.transform(X)
    assert out.shape[0] == len(X)
    assert out.shape[1] == len(preprocessor.get_feature_names_out())
    assert not pd.isna(out).any()


def test_preprocessor_imputes_missing_values():
    preprocessor, X = _fitted_preprocessor()
    X_missing = X.copy()
    X_missing.loc[0, "TotalCharges"] = None
    X_missing.loc[1, "Contract"] = None
    assert not pd.isna(preprocessor.transform(X_missing)).any()


def test_preprocessor_ignores_unknown_categories():
    preprocessor, X = _fitted_preprocessor()
    X_unknown = X.copy()
    X_unknown.loc[0, "PaymentMethod"] = "Cryptocurrency"  # never seen during fit
    out = preprocessor.transform(X_unknown)  # must not raise
    assert out.shape == preprocessor.transform(X).shape
