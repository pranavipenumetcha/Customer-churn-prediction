"""Smoke tests: every dashboard page renders without exceptions.

Skipped until `python -m src.train` has created the model and reports.
"""

from pathlib import Path

import pytest

from src.utils import MODELS_DIR, RAW_DATA_PATH, REPORTS_DIR

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
READY = (MODELS_DIR / "best_model.joblib").exists() and RAW_DATA_PATH.exists() \
    and (REPORTS_DIR / "test_predictions.csv").exists()
pytestmark = pytest.mark.skipif(not READY, reason="run `python -m src.train` first")

PAGES = ["Overview", "Churn Analytics", "Model Performance", "Customer Risk Prediction",
         "Individual Prediction", "Retention Insights"]


def open_page(page):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_PATH, default_timeout=120)
    app.run()
    app.sidebar.radio[0].set_value(page).run()
    return app


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(page):
    app = open_page(page)
    assert not app.exception


def test_sample_batch_prediction_runs():
    app = open_page("Customer Risk Prediction")
    app.main.radio[0].set_value("Use 100 sample customers from the dataset").run()
    assert not app.exception
    assert any(m.label == "Customers scored" and m.value == "100" for m in app.metric)


def test_individual_prediction_form_submits():
    app = open_page("Individual Prediction")
    app.main.button[0].click().run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "Estimated churn probability" in labels and "Risk category" in labels
