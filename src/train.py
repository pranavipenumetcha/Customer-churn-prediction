"""Train, cross-validate and compare churn models, then save the selected one.

Usage (from the project root):
    python -m src.train

What it does:
    1. Loads and cleans the raw data (deterministic, row-level cleaning only).
    2. Splits it 80/20 into train/test, stratified on churn, random_state=42.
    3. Builds one preprocessing ColumnTransformer and wraps it with each model
       in a Pipeline, so imputers/scalers/encoders are fitted on training folds only.
    4. Runs 5-fold stratified cross-validation on the TRAINING set for each model.
    5. Selects a model using cross-validation results only (the test set is not
       used for selection).
    6. Fits every model on the full training set and evaluates it once on the test set.
    7. Saves the selected pipeline + metadata to models/ and all metrics to reports/.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_preprocessing import clean_data, encode_target, get_feature_types, load_raw_data
from src.evaluate import (
    compute_metrics,
    logistic_coefficients,
    permutation_importance_table,
    save_evaluation_plots,
    threshold_analysis,
)
from src.utils import (
    ID_COLUMN,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    ensure_dir,
)

TEST_SIZE = 0.20
CV_FOLDS = 5
DEFAULT_THRESHOLD = 0.50
CV_SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]
# Models whose mean CV ROC-AUC is within this margin of the best are treated as tied.
ROC_AUC_TIE_MARGIN = 0.005

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = REPORTS_DIR / "model_metrics.json"
THRESHOLD_PATH = REPORTS_DIR / "threshold_analysis.csv"
IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.csv"
COEFFICIENTS_PATH = REPORTS_DIR / "logistic_coefficients.csv"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned DataFrame into features X (no ID, no target) and binary target y."""
    X = df.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    y = encode_target(df[TARGET_COLUMN])
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series):
    """80/20 train/test split, stratified so both sets keep the same churn rate."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


# ---------------------------------------------------------------------------
# Preprocessing + models
# ---------------------------------------------------------------------------
def build_preprocessor(numerical: list[str], categorical: list[str]) -> ColumnTransformer:
    """Imputation + scaling for numbers, imputation + one-hot encoding for categories.

    Nothing here is fitted yet. It is fitted inside each Pipeline, on training
    data only, which is what prevents data leakage.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # handle_unknown="ignore": an unseen category becomes all zeros instead of an error.
            # Dense output keeps things simple for HistGradientBoosting (only ~45 columns).
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numerical),
            ("cat", categorical_pipeline, categorical),
        ]
    )


def get_models() -> dict:
    """The three candidate models, in order of increasing complexity.

    All use default class weights so that predict_proba stays a genuine
    probability estimate; the churn/no-churn trade-off is handled later by
    choosing the decision threshold.
    """
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,  # limits overfitting on a ~5.6k-row training set
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        # HistGradientBoosting: scikit-learn's fast, modern gradient boosting.
        # Chosen over GradientBoostingClassifier because it trains much faster,
        # supports missing values natively and has built-in regularisation.
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }


def build_pipeline(model, numerical: list[str], categorical: list[str]) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numerical, categorical)),
            ("model", model),
        ]
    )


# ---------------------------------------------------------------------------
# Cross-validation + selection
# ---------------------------------------------------------------------------
def cross_validate_model(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """5-fold stratified CV on the training set. Returns mean and std per metric."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=1)
    return {
        metric: {
            "mean": round(float(np.mean(scores[f"test_{metric}"])), 4),
            "std": round(float(np.std(scores[f"test_{metric}"])), 4),
        }
        for metric in CV_SCORING
    }


def select_best_model(cv_results: dict) -> tuple[str, str]:
    """Pick a model using cross-validation results only.

    Rule:
      1. Highest mean CV ROC-AUC (threshold-independent ranking quality).
      2. Models within ROC_AUC_TIE_MARGIN of the best count as tied; among them
         prefer the higher mean CV F1 for the churn class.
      3. If still tied, prefer the simpler model (dictionary order = simplest first).
    """
    best_auc = max(r["roc_auc"]["mean"] for r in cv_results.values())
    tied = [name for name, r in cv_results.items() if best_auc - r["roc_auc"]["mean"] <= ROC_AUC_TIE_MARGIN]
    best_f1 = max(cv_results[name]["f1"]["mean"] for name in tied)
    finalists = [name for name in tied if cv_results[name]["f1"]["mean"] == best_f1]
    selected = finalists[0]

    if len(tied) == 1:
        reason = f"{selected} had the highest mean CV ROC-AUC ({best_auc:.4f})."
    else:
        reason = (
            f"{', '.join(tied)} were within {ROC_AUC_TIE_MARGIN} mean CV ROC-AUC of the best "
            f"({best_auc:.4f}), so they were treated as tied; {selected} had the highest "
            f"mean CV F1 ({best_f1:.4f}) among them."
        )
    return selected, reason


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def run_training(save: bool = True) -> dict:
    df = clean_data(load_raw_data())
    X, y = prepare_features_and_target(df)
    numerical, categorical = get_feature_types(X)
    X_train, X_test, y_train, y_test = split_data(X, y)

    print(f"Train: {len(X_train):,} rows (churn {y_train.mean():.2%}) | "
          f"Test: {len(X_test):,} rows (churn {y_test.mean():.2%})")

    cv_results, test_results, fitted, test_probas = {}, {}, {}, {}
    for name, model in get_models().items():
        print(f"\n[{name}] cross-validating on training set...")
        pipeline = build_pipeline(model, numerical, categorical)
        cv_results[name] = cross_validate_model(pipeline, X_train, y_train)

        pipeline.fit(X_train, y_train)  # final fit on the full training set
        proba = pipeline.predict_proba(X_test)[:, 1]
        test_results[name] = compute_metrics(y_test, proba, DEFAULT_THRESHOLD)
        fitted[name], test_probas[name] = pipeline, proba
        print(f"  CV ROC-AUC {cv_results[name]['roc_auc']['mean']:.4f} "
              f"| test ROC-AUC {test_results[name]['roc_auc']:.4f}")

    selected, reason = select_best_model(cv_results)
    print(f"\nSelected model: {selected}\nReason: {reason}")

    results = {
        "selected_model": selected,
        "selection_reason": reason,
        "selection_rule": (
            "Highest mean 5-fold CV ROC-AUC on the training set; models within "
            f"{ROC_AUC_TIE_MARGIN} are tied and broken by CV F1, then simplicity. "
            "The test set was not used for selection."
        ),
        "threshold": DEFAULT_THRESHOLD,
        "data": {
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "train_churn_rate": round(float(y_train.mean()), 4),
            "test_churn_rate": round(float(y_test.mean()), 4),
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "random_state": RANDOM_STATE,
        },
        "cross_validation": cv_results,
        "test": test_results,
        "threshold_analysis": threshold_analysis(y_test, test_probas[selected]).to_dict(orient="records"),
    }

    if save:
        save_artifacts(fitted[selected], selected, results, numerical, categorical)
        save_evaluation_plots(y_test, test_probas, selected, DEFAULT_THRESHOLD)
        save_analysis_outputs(fitted[selected], X_test, y_test, test_probas)

    results["_fitted"] = fitted
    results["_split"] = (X_train, X_test, y_train, y_test)
    results["_test_probas"] = test_probas
    return results


def save_artifacts(pipeline: Pipeline, model_name: str, results: dict,
                   numerical: list[str], categorical: list[str]) -> None:
    """Save the selected pipeline with its metadata, and all metrics as JSON."""
    ensure_dir(MODELS_DIR)
    ensure_dir(REPORTS_DIR)
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    artifact = {
        "pipeline": pipeline,
        "model_name": model_name,
        "threshold": results["threshold"],
        "numerical_features": numerical,
        "categorical_features": categorical,
        "input_features": numerical + categorical,
        "transformed_feature_names": feature_names,
        "metrics": {"cross_validation": results["cross_validation"][model_name],
                    "test": results["test"][model_name]},
        "sklearn_version": sklearn.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    joblib.dump(artifact, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved model  -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")


def save_analysis_outputs(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series,
                          test_probas: dict) -> None:
    """Save test-set analysis tables used by notebook 03 and the dashboard.

    None of these files contain customer IDs.
    """
    selected_proba = pipeline.predict_proba(X_test)[:, 1]
    threshold_analysis(y_test, selected_proba).to_csv(THRESHOLD_PATH, index=False)

    print("Computing permutation importance on the test set...")
    permutation_importance_table(pipeline, X_test, y_test).to_csv(IMPORTANCE_PATH, index=False)

    if hasattr(pipeline.named_steps["model"], "coef_"):
        logistic_coefficients(pipeline).to_csv(COEFFICIENTS_PATH, index=False)
    elif COEFFICIENTS_PATH.exists():
        COEFFICIENTS_PATH.unlink()  # stale file from a previous linear model

    test_predictions = pd.DataFrame({"actual_churn": y_test.to_numpy()})
    for name, proba in test_probas.items():
        test_predictions[f"proba_{name}"] = np.round(proba, 6)
    test_predictions.to_csv(TEST_PREDICTIONS_PATH, index=False)
    print(f"Saved analysis tables -> {REPORTS_DIR}")


def comparison_table(results: dict) -> pd.DataFrame:
    """Side-by-side CV (mean) and test metrics for every model."""
    rows = []
    for name in results["cross_validation"]:
        cv = results["cross_validation"][name]
        test = results["test"][name]
        for metric in CV_SCORING:
            rows.append({
                "model": name,
                "metric": metric,
                "cv_mean": cv[metric]["mean"],
                "cv_std": cv[metric]["std"],
                "test": test[metric],
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    output = run_training(save=True)
    table = comparison_table(output).pivot(index="model", columns="metric", values=["cv_mean", "test"])
    pd.set_option("display.width", 160)
    print("\n", table.round(4))
