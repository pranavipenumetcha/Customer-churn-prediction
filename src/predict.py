"""Reusable churn prediction: validate input, score customers, assign risk categories.

Used by the dashboard, the notebooks and the command line. No Streamlit code here.

Command-line usage (from the project root):
    python -m src.predict                                  # scores the raw dataset
    python -m src.predict --input my_customers.csv --output my_predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.utils import ID_COLUMN, MODELS_DIR, RAW_DATA_PATH, REPORTS_DIR, TARGET_COLUMN

DEFAULT_MODEL_PATH = MODELS_DIR / "best_model.joblib"
DEFAULT_OUTPUT_PATH = REPORTS_DIR / "customer_risk_predictions.csv"

# Default risk bands on predicted churn probability (configurable everywhere).
LOW_RISK_UPPER = 0.30   # probability < 0.30            -> Low Risk
HIGH_RISK_LOWER = 0.60  # 0.30 <= probability < 0.60    -> Medium Risk; >= 0.60 -> High Risk
RISK_ORDER = ["High Risk", "Medium Risk", "Low Risk"]

NUMERIC_INPUTS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


class InputValidationError(ValueError):
    """Raised when customer data cannot be scored; the message is safe to show to users."""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_model_artifact(path: Path | str = DEFAULT_MODEL_PATH) -> dict:
    """Load the saved pipeline + metadata produced by `python -m src.train`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at '{path}'. Run `python -m src.train` first."
        )
    artifact = joblib.load(path)
    required = {"pipeline", "model_name", "threshold", "input_features"}
    missing = required - set(artifact)
    if missing:
        raise ValueError(f"Model file is missing keys: {sorted(missing)}. Re-run training.")
    return artifact


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_and_prepare(df: pd.DataFrame, required_features: list[str]) -> pd.DataFrame:
    """Check columns and types, then return a clean feature DataFrame for the pipeline.

    - Missing required columns -> InputValidationError (lists them).
    - Extra columns (customerID, Churn, anything else) are ignored.
    - Blank / missing values are allowed: the saved pipeline's imputers fill them.
    - Non-numeric text in numeric columns, negative numbers, or SeniorCitizen
      values other than 0/1 (or Yes/No) -> InputValidationError.
    """
    if df is None or len(df) == 0:
        raise InputValidationError("The input contains no rows.")

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in required_features if c not in df.columns]
    if missing:
        raise InputValidationError(
            f"Missing required column(s): {', '.join(missing)}. "
            "The file must have the same feature columns as the original dataset "
            "(customerID and Churn are optional)."
        )

    X = df[required_features].copy()

    # Text columns: strip spaces; empty strings become missing.
    for col in X.columns:
        if col not in NUMERIC_INPUTS:
            text = X[col].astype("string").str.strip()
            text = text.mask(text == "")
            X[col] = text.astype(object).where(text.notna(), np.nan)

    # SeniorCitizen may come as 0/1 or Yes/No.
    if "SeniorCitizen" in X.columns:
        X["SeniorCitizen"] = X["SeniorCitizen"].replace({"Yes": 1, "No": 0, "yes": 1, "no": 0})

    errors = []
    for col in [c for c in NUMERIC_INPUTS if c in X.columns]:
        raw = X[col]
        as_text = raw.astype("string").str.strip()
        converted = pd.to_numeric(as_text, errors="coerce")
        bad = as_text.notna() & (as_text != "") & converted.isna()
        if bad.any():
            examples = ", ".join(repr(v) for v in as_text[bad].unique()[:3])
            errors.append(f"'{col}' must be numeric (found {examples} in {int(bad.sum())} row(s))")
        if (converted < 0).any():
            errors.append(f"'{col}' cannot be negative ({int((converted < 0).sum())} row(s))")
        X[col] = converted.astype(float)

    if "SeniorCitizen" in X.columns:
        invalid_senior = X["SeniorCitizen"].notna() & ~X["SeniorCitizen"].isin([0, 1])
        if invalid_senior.any():
            errors.append("'SeniorCitizen' must be 0/1 or Yes/No")

    if errors:
        raise InputValidationError("Invalid values: " + "; ".join(errors) + ".")

    # Same rule as training: brand-new customers (tenure 0) with no total have been billed 0.
    if {"TotalCharges", "tenure"} <= set(X.columns):
        new_blank = X["TotalCharges"].isna() & (X["tenure"] == 0)
        X.loc[new_blank, "TotalCharges"] = 0.0

    return X


# ---------------------------------------------------------------------------
# Risk categories
# ---------------------------------------------------------------------------
def assign_risk_category(probabilities, low_upper: float = LOW_RISK_UPPER,
                         high_lower: float = HIGH_RISK_LOWER) -> pd.Series:
    """Map churn probabilities to Low / Medium / High Risk.

    Low: p < low_upper; Medium: low_upper <= p < high_lower; High: p >= high_lower.
    """
    if not 0 < low_upper < high_lower < 1:
        raise ValueError("Risk thresholds must satisfy 0 < low_upper < high_lower < 1.")
    p = np.asarray(probabilities, dtype=float)
    categories = np.select([p >= high_lower, p >= low_upper], ["High Risk", "Medium Risk"], "Low Risk")
    return pd.Series(pd.Categorical(categories, categories=RISK_ORDER, ordered=True))


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict_churn(
    df: pd.DataFrame,
    artifact: dict | None = None,
    threshold: float | None = None,
    low_upper: float = LOW_RISK_UPPER,
    high_lower: float = HIGH_RISK_LOWER,
    sort: bool = True,
) -> pd.DataFrame:
    """Score customers and return ID, probability, predicted label and risk category.

    Args:
        df: customer rows with the original feature columns (customerID optional).
        artifact: loaded model artifact; loaded from models/ when omitted.
        threshold: probability at or above which a customer is labelled a churner;
            defaults to the threshold saved with the model.
        low_upper / high_lower: risk-band boundaries.
        sort: sort by churn probability, highest first.
    """
    artifact = artifact or load_model_artifact()
    threshold = artifact["threshold"] if threshold is None else threshold
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")

    X = validate_and_prepare(df, artifact["input_features"])
    proba = artifact["pipeline"].predict_proba(X)[:, 1]

    result = pd.DataFrame(index=df.index)
    if ID_COLUMN in df.columns:
        result[ID_COLUMN] = df[ID_COLUMN].values
    result["churn_probability"] = np.round(proba, 4)
    result["predicted_churn"] = np.where(proba >= threshold, "Yes", "No")
    result["risk_category"] = assign_risk_category(proba, low_upper, high_lower).values

    if sort:
        result = result.sort_values("churn_probability", ascending=False)
    return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Explanation (linear models only)
# ---------------------------------------------------------------------------
def explain_prediction(customer: pd.DataFrame, artifact: dict, reference: pd.DataFrame,
                       top_n: int = 3) -> pd.DataFrame | None:
    """Per-feature contributions to one customer's predicted log-odds of churn.

    For a linear model: contribution = coefficient x (customer's transformed value
    minus the average transformed value of `reference` customers), summed per
    original input column. Positive = pushes this customer's predicted risk above
    an average customer's; negative = pulls it below. These describe the model's
    reasoning, not causes of churn.

    Returns None for non-linear models (no coefficients).
    """
    model = artifact["pipeline"].named_steps["model"]
    if not hasattr(model, "coef_"):
        return None

    features = artifact["input_features"]
    preprocessor = artifact["pipeline"].named_steps["preprocessor"]
    x_customer = preprocessor.transform(validate_and_prepare(customer.iloc[[0]], features))[0]
    x_reference = preprocessor.transform(validate_and_prepare(reference, features)).mean(axis=0)
    contributions = model.coef_[0] * (x_customer - x_reference)

    names = preprocessor.get_feature_names_out()
    numerical = set(artifact.get("numerical_features", []))
    # Longest names first so e.g. "StreamingTV" never matches a column called "Streaming".
    categorical = sorted(artifact.get("categorical_features", []), key=len, reverse=True)

    def original_column(name: str) -> str:
        bare = name.split("__", 1)[-1]
        if bare in numerical:
            return bare
        return next((c for c in categorical if bare.startswith(c + "_")), bare)

    table = (
        pd.DataFrame({"feature": [original_column(n) for n in names], "contribution": contributions})
        .groupby("feature", as_index=False)["contribution"].sum()
    )
    table["customer_value"] = [customer.iloc[0][f] for f in table["feature"]]
    table = table.reindex(table["contribution"].abs().sort_values(ascending=False).index)
    return table.head(top_n * 2).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score customers for churn risk.")
    parser.add_argument("--input", default=str(RAW_DATA_PATH), help="CSV of customers to score")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="where to save predictions")
    parser.add_argument("--threshold", type=float, default=None, help="classification threshold")
    args = parser.parse_args()

    customers = pd.read_csv(args.input)
    predictions = predict_churn(customers, threshold=args.threshold)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)

    print(f"Scored {len(predictions):,} customers -> {args.output}")
    print(predictions["risk_category"].value_counts().reindex(RISK_ORDER).to_string())
    if TARGET_COLUMN in customers.columns:
        print("\nNote: customers in the training split were seen by the model, so their scores "
              "are slightly optimistic. Use the test-set results in reports/ for evaluation.")


if __name__ == "__main__":
    main()
