"""Tests for the prediction API (src/predict.py).

A small pipeline is trained on synthetic rows so these tests never depend on
models/best_model.joblib existing.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.data_preprocessing import clean_data, get_feature_types
from src.predict import InputValidationError, assign_risk_category, predict_churn
from src.train import build_pipeline, prepare_features_and_target
from tests.test_preprocessing import make_sample


@pytest.fixture(scope="module")
def artifact():
    # Repeat the 3 sample customers so the tiny model has enough rows to fit.
    data = clean_data(pd.concat([make_sample()] * 10, ignore_index=True))
    X, y = prepare_features_and_target(data)
    numerical, categorical = get_feature_types(X)
    pipeline = build_pipeline(LogisticRegression(max_iter=500), numerical, categorical).fit(X, y)
    return {
        "pipeline": pipeline,
        "model_name": "test-model",
        "threshold": 0.5,
        "input_features": numerical + categorical,
    }


def test_prediction_output_shape_and_columns(artifact):
    customers = make_sample()
    result = predict_churn(customers, artifact=artifact)
    assert len(result) == len(customers)
    assert list(result.columns) == ["customerID", "churn_probability", "predicted_churn", "risk_category"]


def test_probabilities_between_zero_and_one_and_sorted(artifact):
    result = predict_churn(make_sample(), artifact=artifact)
    assert result["churn_probability"].between(0, 1).all()
    assert result["churn_probability"].is_monotonic_decreasing


def test_works_without_target_or_id_columns(artifact):
    customers = make_sample().drop(columns=["Churn", "customerID"])
    result = predict_churn(customers, artifact=artifact)
    assert "customerID" not in result.columns
    assert len(result) == 3


def test_risk_category_boundaries():
    cats = assign_risk_category([0.0, 0.29, 0.30, 0.59, 0.60, 1.0]).astype(str).tolist()
    assert cats == ["Low Risk", "Low Risk", "Medium Risk", "Medium Risk", "High Risk", "High Risk"]


def test_risk_category_thresholds_are_configurable():
    cats = assign_risk_category([0.15, 0.25, 0.45], low_upper=0.2, high_lower=0.4).astype(str).tolist()
    assert cats == ["Low Risk", "Medium Risk", "High Risk"]


def test_invalid_risk_thresholds_rejected():
    with pytest.raises(ValueError):
        assign_risk_category([0.5], low_upper=0.7, high_lower=0.3)


def test_threshold_controls_predicted_label(artifact):
    low = predict_churn(make_sample(), artifact=artifact, threshold=0.01)
    high = predict_churn(make_sample(), artifact=artifact, threshold=0.99)
    assert (low["predicted_churn"] == "Yes").sum() >= (high["predicted_churn"] == "Yes").sum()


def test_unknown_category_does_not_crash(artifact):
    customers = make_sample()
    customers.loc[0, "PaymentMethod"] = "Cryptocurrency"
    customers.loc[1, "Contract"] = "Five year"
    result = predict_churn(customers, artifact=artifact)
    assert result["churn_probability"].between(0, 1).all()


def test_missing_values_are_imputed(artifact):
    customers = make_sample()
    customers.loc[0, "MonthlyCharges"] = np.nan
    customers.loc[1, "InternetService"] = None
    customers.loc[2, "TotalCharges"] = " "  # tenure 0 -> treated as 0.0
    result = predict_churn(customers, artifact=artifact)
    assert result["churn_probability"].notna().all()


def test_missing_columns_give_clear_error(artifact):
    customers = make_sample().drop(columns=["Contract", "tenure"])
    with pytest.raises(InputValidationError, match="Missing required column.*Contract.*tenure|tenure.*Contract"):
        predict_churn(customers, artifact=artifact)


def test_non_numeric_values_give_clear_error(artifact):
    customers = make_sample()
    customers["tenure"] = customers["tenure"].astype(object)
    customers.loc[0, "tenure"] = "twelve"
    with pytest.raises(InputValidationError, match="tenure.*numeric"):
        predict_churn(customers, artifact=artifact)


def test_negative_values_give_clear_error(artifact):
    customers = make_sample()
    customers.loc[0, "MonthlyCharges"] = -5
    with pytest.raises(InputValidationError, match="negative"):
        predict_churn(customers, artifact=artifact)


def test_empty_input_rejected(artifact):
    with pytest.raises(InputValidationError, match="no rows"):
        predict_churn(make_sample().iloc[0:0], artifact=artifact)


def test_explain_prediction_returns_named_contributions(artifact):
    from src.predict import explain_prediction

    customers = make_sample()
    artifact = {**artifact,
                "numerical_features": ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"],
                "categorical_features": [c for c in artifact["input_features"]
                                         if c not in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")]}
    table = explain_prediction(customers.iloc[[0]], artifact, reference=customers, top_n=3)
    assert {"feature", "contribution", "customer_value"} <= set(table.columns)
    assert set(table["feature"]) <= set(artifact["input_features"])
    assert len(table) <= 6
