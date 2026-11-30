"""Customer Churn Prediction & Retention Analytics - Streamlit dashboard.

Run from the project root (after `python -m src.train`):
    python -m streamlit run app/streamlit_app.py

The UI only displays results; all data cleaning, prediction and analytics logic
lives in src/ so it is shared with the notebooks and tests.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import matplotlib

# Draw to images only. The default desktop backend on Windows (Tk) can crash when
# figures are created or cleaned up outside the main thread, which Streamlit does.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import streamlit as st  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import add_tenure_group, churn_rate_by  # noqa: E402
from src.data_preprocessing import clean_data, load_raw_data  # noqa: E402
from src.evaluate import (  # noqa: E402
    compute_metrics,
    plot_confusion_matrix,
    plot_precision_recall_curves,
    plot_roc_curves,
    threshold_analysis,
)
from src.predict import (  # noqa: E402
    HIGH_RISK_LOWER,
    LOW_RISK_UPPER,
    RISK_ORDER,
    InputValidationError,
    assign_risk_category,
    explain_prediction,
    load_model_artifact,
    predict_churn,
)
from src.utils import ID_COLUMN, REPORTS_DIR, TARGET_COLUMN  # noqa: E402

st.set_page_config(page_title="Churn Prediction & Retention Analytics", page_icon="📉", layout="wide")
sns.set_theme(style="whitegrid")

CHURN_COLORS = {"No": "#4C72B0", "Yes": "#DD8452"}
RISK_COLORS = {"High Risk": "#C44E52", "Medium Risk": "#DD8452", "Low Risk": "#55A868"}
# Charge columns overlap heavily with tenure and services, so their individual
# linear contributions are misleading (see notebook 03); they are left out of
# the plain-language explanation but still count towards the probability.
EXPLANATION_EXCLUDED = {"MonthlyCharges", "TotalCharges"}
PAGES = [
    "Overview",
    "Churn Analytics",
    "Model Performance",
    "Customer Risk Prediction",
    "Individual Prediction",
    "Retention Insights",
]


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_artifact() -> dict:
    return load_model_artifact()


@st.cache_data(show_spinner=False)
def get_raw_data() -> pd.DataFrame:
    return load_raw_data()


@st.cache_data(show_spinner=False)
def get_clean_data() -> pd.DataFrame:
    return add_tenure_group(clean_data(get_raw_data()))


@st.cache_data(show_spinner=False)
def get_reports() -> dict:
    return {
        "metrics": json.loads((REPORTS_DIR / "model_metrics.json").read_text(encoding="utf-8")),
        "test_predictions": pd.read_csv(REPORTS_DIR / "test_predictions.csv"),
        "importance": pd.read_csv(REPORTS_DIR / "feature_importance.csv"),
    }


@st.cache_data(show_spinner=False)
def get_all_probabilities() -> pd.DataFrame:
    """Churn probability for every customer in the dataset (threshold applied later)."""
    scored = predict_churn(get_raw_data(), artifact=get_artifact(), sort=False)
    return scored[[ID_COLUMN, "churn_probability"]]


def load_everything():
    """Load model, data and reports, stopping with a helpful message if anything is missing."""
    try:
        artifact = get_artifact()
    except FileNotFoundError:
        st.error("No trained model found. In the project folder run `python -m src.train`, then refresh.")
        st.stop()
    try:
        data = get_clean_data()
    except FileNotFoundError:
        st.error("Dataset not found. Run `python -m src.download_data` (or place the Kaggle CSV in "
                 "`data/raw/`), then refresh.")
        st.stop()
    try:
        reports = get_reports()
    except FileNotFoundError:
        st.error("Evaluation reports are missing. Run `python -m src.train`, then refresh.")
        st.stop()
    return artifact, data, reports


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def pct(x: float) -> str:
    return f"{x:.1%}"


def churn_rate_bar(df: pd.DataFrame, column: str, title: str, order=None, horizontal=False):
    """Matplotlib bar chart of churn rate per group, with counts and the overall rate."""
    table = churn_rate_by(df, column)
    if order is not None:
        table = table.reindex([o for o in order if o in table.index])
    overall = (df[TARGET_COLUMN] == "Yes").mean() * 100
    labels = table.index.astype(str)
    colors = ["#DD8452" if r > overall else "#4C72B0" for r in table["churn_rate_pct"]]
    texts = [f"{r:.1f}% (n={n:,})" for r, n in zip(table["churn_rate_pct"], table["customers"])]

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    if horizontal:
        bars = ax.barh(labels, table["churn_rate_pct"], color=colors)
        ax.axvline(overall, ls="--", color="grey", lw=1, label=f"Overall {overall:.1f}%")
        ax.invert_yaxis()
        ax.set_xlabel("Churn rate (%)")
        ax.set_xlim(0, max(table["churn_rate_pct"].max() * 1.45, 1))
    else:
        bars = ax.bar(labels, table["churn_rate_pct"], color=colors)
        ax.axhline(overall, ls="--", color="grey", lw=1, label=f"Overall {overall:.1f}%")
        ax.set_ylabel("Churn rate (%)")
        ax.set_ylim(0, max(table["churn_rate_pct"].max() * 1.3, 1))
    ax.bar_label(bars, labels=texts, padding=3, fontsize=8)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def show(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def sidebar_settings(artifact: dict):
    st.sidebar.title("📉 Churn Analytics")
    page = st.sidebar.radio("Go to", PAGES, label_visibility="collapsed")

    st.sidebar.divider()
    st.sidebar.subheader("Prediction settings")
    threshold = st.sidebar.slider(
        "Classification threshold", 0.05, 0.95, float(artifact["threshold"]), 0.01,
        help="Customers with a churn probability at or above this value are labelled 'likely to churn'. "
             "Lower = more customers flagged (higher recall, lower precision).",
    )
    low_upper, high_lower = st.sidebar.slider(
        "Risk band boundaries", 0.05, 0.95, (LOW_RISK_UPPER, HIGH_RISK_LOWER), 0.01,
        help="Low Risk below the first value, High Risk at or above the second, Medium in between.",
    )
    if low_upper >= high_lower:
        st.sidebar.error("The two risk boundaries must be different.")
        st.stop()
    st.sidebar.caption(
        f"Low < {low_upper:.2f} ≤ Medium < {high_lower:.2f} ≤ High\n\n"
        f"Model: **{artifact['model_name']}**"
    )
    return page, threshold, low_upper, high_lower


# ---------------------------------------------------------------------------
# Section A: Overview
# ---------------------------------------------------------------------------
def page_overview(artifact, data, reports, threshold, low_upper, high_lower):
    st.title("Customer Churn Prediction & Retention Analytics")
    st.caption("IBM Telco Customer Churn dataset · predictions are estimates, not guarantees")

    scores = get_all_probabilities()
    probs = scores["churn_probability"]
    predicted = int((probs >= threshold).sum())
    risk = assign_risk_category(probs, low_upper, high_lower)
    high_risk = int((risk == "High Risk").sum())

    c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 1.5])
    c1.metric("Total customers", f"{len(data):,}")
    c2.metric("Actual churn rate", pct((data[TARGET_COLUMN] == "Yes").mean()))
    c3.metric("Predicted to churn", f"{predicted:,}", help=f"Probability ≥ {threshold:.2f}")
    c4.metric("High-risk customers", f"{high_risk:,}", help=f"Probability ≥ {high_lower:.2f}")
    c5.metric("Selected model", artifact["model_name"])

    st.info(
        "Customer counts above score the whole dataset. 80% of these customers were used to train the "
        "model, so these counts are slightly optimistic. Honest performance figures come from the "
        "held-out test set (Model Performance page)."
    )

    left, right = st.columns(2)
    with left:
        counts = risk.value_counts().reindex(RISK_ORDER).fillna(0).astype(int)
        fig, ax = plt.subplots(figsize=(6, 3.4))
        bars = ax.bar(counts.index, counts.values, color=[RISK_COLORS[r] for r in counts.index])
        ax.bar_label(bars, labels=[f"{v:,} ({v / len(risk):.0%})" for v in counts.values], padding=3)
        ax.set_title("Customers by predicted risk band")
        ax.set_ylabel("Customers")
        ax.set_ylim(0, counts.max() * 1.2)
        show(fig)
    with right:
        test = reports["test_predictions"]
        y_test, proba = test["actual_churn"], test[f"proba_{artifact['model_name']}"]
        m = compute_metrics(y_test, proba, threshold)
        st.markdown(f"**Held-out test set at threshold {threshold:.2f}** ({len(y_test):,} customers the model never saw)")
        t1, t2, t3 = st.columns(3)
        t1.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
        t2.metric("Recall (churners caught)", pct(m["recall"]))
        t3.metric("Precision (flags correct)", pct(m["precision"]))
        tiers = pd.DataFrame({"band": assign_risk_category(proba, low_upper, high_lower).values, "churn": y_test})
        tier_table = tiers.groupby("band", observed=True)["churn"].agg(["size", "mean"])
        tier_table.columns = ["Test customers", "Actual churn rate"]
        tier_table["Actual churn rate"] = tier_table["Actual churn rate"].map(pct)
        st.markdown("Actual churn within each predicted band (test set):")
        st.dataframe(tier_table, width="stretch")


# ---------------------------------------------------------------------------
# Section B: Churn Analytics
# ---------------------------------------------------------------------------
def page_analytics(data):
    st.title("Churn Analytics")
    st.caption("Descriptive patterns in historical data: associations, not causes.")

    with st.expander("Filters", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        contracts = f1.multiselect("Contract", sorted(data["Contract"].unique()))
        internet = f2.multiselect("Internet service", sorted(data["InternetService"].unique()))
        payment = f3.multiselect("Payment method", sorted(data["PaymentMethod"].unique()))
        senior = f4.selectbox("Senior citizen", ["All", "Yes", "No"])
        tenure_range = st.slider("Tenure (months)", 0, int(data["tenure"].max()), (0, int(data["tenure"].max())))

    view = data[data["tenure"].between(*tenure_range)]
    if contracts:
        view = view[view["Contract"].isin(contracts)]
    if internet:
        view = view[view["InternetService"].isin(internet)]
    if payment:
        view = view[view["PaymentMethod"].isin(payment)]
    if senior != "All":
        view = view[view["SeniorCitizen"] == (1 if senior == "Yes" else 0)]

    if view.empty:
        st.warning("No customers match these filters. Widen the selection.")
        return

    k1, k2, k3 = st.columns(3)
    k1.metric("Customers in selection", f"{len(view):,}")
    k2.metric("Churned", f"{(view[TARGET_COLUMN] == 'Yes').sum():,}")
    k3.metric("Churn rate in selection", pct((view[TARGET_COLUMN] == "Yes").mean()))

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        counts = view[TARGET_COLUMN].value_counts().reindex(["No", "Yes"]).fillna(0).astype(int)
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        bars = ax.bar(["Stayed (No)", "Churned (Yes)"], counts.values, color=[CHURN_COLORS["No"], CHURN_COLORS["Yes"]])
        ax.bar_label(bars, labels=[f"{v:,} ({v / counts.sum():.1%})" for v in counts.values], padding=3)
        ax.set_title("Churn distribution")
        ax.set_ylabel("Customers")
        ax.set_ylim(0, counts.max() * 1.2)
        fig.tight_layout()
        show(fig)
    with r1c2:
        show(churn_rate_bar(view, "Contract", "Churn rate by contract type",
                            order=["Month-to-month", "One year", "Two year"]))

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        show(churn_rate_bar(view, "tenure_group", "Churn rate by tenure group"))
    with r2c2:
        show(churn_rate_bar(view, "InternetService", "Churn rate by internet service",
                            order=["DSL", "Fiber optic", "No"]))

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        sns.boxplot(data=view, x=TARGET_COLUMN, y="MonthlyCharges", order=["No", "Yes"],
                    hue=TARGET_COLUMN, palette=CHURN_COLORS, legend=False, ax=ax)
        ax.set_title("Monthly charges by churn status")
        ax.set_xlabel("Churned?")
        ax.set_ylabel("Monthly charges ($)")
        fig.tight_layout()
        show(fig)
    with r3c2:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        sns.histplot(data=view, x="MonthlyCharges", hue=TARGET_COLUMN, bins=30, multiple="stack",
                     palette=CHURN_COLORS, hue_order=["No", "Yes"], ax=ax)
        ax.set_title("Monthly charges distribution")
        ax.set_xlabel("Monthly charges ($)")
        ax.set_ylabel("Customers")
        fig.tight_layout()
        show(fig)


# ---------------------------------------------------------------------------
# Section C: Model Performance
# ---------------------------------------------------------------------------
def page_model_performance(artifact, reports, threshold):
    st.title("Model Performance")
    metrics = reports["metrics"]
    selected = metrics["selected_model"]
    st.success(f"**Selected model: {selected}.** {metrics['selection_reason']}")
    st.caption(metrics["selection_rule"])

    names = list(metrics["cross_validation"])
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

    st.subheader("1 · Cross-validation on the training set")
    st.caption(f"{metrics['data']['cv_folds']}-fold stratified CV on {metrics['data']['n_train']:,} training customers "
               "(mean ± std). Used for model selection.")
    cv_table = pd.DataFrame(
        {lab: [f"{metrics['cross_validation'][n][k]['mean']:.3f} ± {metrics['cross_validation'][n][k]['std']:.3f}"
               for n in names] for k, lab in zip(keys, labels)},
        index=names,
    )
    st.dataframe(cv_table, width="stretch")

    st.subheader("2 · Held-out test set")
    st.caption(f"{metrics['data']['n_test']:,} customers never used for training or selection. "
               f"Metrics recomputed at the sidebar threshold ({threshold:.2f}); ROC-AUC does not depend on it.")
    test = reports["test_predictions"]
    y_test = test["actual_churn"]
    test_metrics = {n: compute_metrics(y_test, test[f"proba_{n}"], threshold) for n in names}
    test_table = pd.DataFrame({lab: [test_metrics[n][k] for n in names] for k, lab in zip(keys, labels)}, index=names)
    st.dataframe(test_table.style.format("{:.3f}").highlight_max(axis=0, color="#d4edda"), width="stretch")

    c1, c2 = st.columns([1, 1.6])
    with c1:
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        plot_confusion_matrix(y_test, test[f"proba_{selected}"], selected, threshold, ax=ax)
        fig.tight_layout()
        show(fig)
        cm = test_metrics[selected]["confusion_matrix"]
        st.caption(f"Caught {cm['tp']} of {cm['tp'] + cm['fn']} churners; {cm['fp']} false alarms; "
                   f"{cm['fn']} churners missed.")
    with c2:
        probas = {n: test[f"proba_{n}"] for n in names}
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        plot_roc_curves(y_test, probas, ax=axes[0])
        plot_precision_recall_curves(y_test, probas, ax=axes[1])
        for ax in axes:
            ax.legend(fontsize=7)
        fig.tight_layout()
        show(fig)

    st.subheader("3 · Threshold trade-off (selected model, test set)")
    table = threshold_analysis(y_test, test[f"proba_{selected}"], sorted({0.3, 0.4, 0.5, 0.6, 0.7, round(threshold, 2)}))
    st.dataframe(
        table.rename(columns={"threshold": "Threshold", "precision": "Precision", "recall": "Recall", "f1": "F1",
                              "predicted_churners": "Customers flagged", "churners_caught": "Churners caught",
                              "churners_missed": "Churners missed", "false_alarms": "False alarms"})
        .style.format({"Threshold": "{:.2f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}),
        width="stretch", hide_index=True,
    )
    st.caption("A lower threshold catches more churners but adds false alarms. Without real costs for a missed "
               "churner and for an offer, no threshold can be called optimal.")

    st.subheader("4 · What the model relies on")
    imp = reports["importance"].head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(imp["feature"], imp["importance_mean"], xerr=imp["importance_std"], color="#4C72B0", capsize=3)
    ax.set_title("Top 10 features: permutation importance on the test set")
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    fig.tight_layout()
    show(fig)
    st.caption("Importance shows what the model uses for its predictions. It does not show that a feature causes churn.")

    with st.expander("What do these metrics mean for churn?"):
        st.markdown(
            "- **Accuracy:** share of all customers classified correctly. Predicting 'nobody churns' already "
            "scores ~73%, so it is not enough on its own.\n"
            "- **Precision:** of the customers flagged, how many actually churn (wasted outreach when low).\n"
            "- **Recall:** of the customers who churn, how many are caught (lost customers when low).\n"
            "- **F1:** balance of precision and recall.\n"
            "- **ROC-AUC:** how well the model ranks churners above non-churners, independent of threshold."
        )


# ---------------------------------------------------------------------------
# Section D: Batch prediction
# ---------------------------------------------------------------------------
def page_batch_prediction(artifact, threshold, low_upper, high_lower):
    st.title("Customer Risk Prediction")
    st.markdown(
        "Upload a CSV with the **same feature columns as the original dataset**. `customerID` is "
        "recommended and `Churn` is optional and ignored. Missing values are filled by the saved pipeline, "
        "and unknown categories are handled safely."
    )

    template = pd.DataFrame(columns=[ID_COLUMN] + artifact["input_features"])
    st.download_button("Download blank CSV template", template.to_csv(index=False), "customer_template.csv",
                       "text/csv")

    source = st.radio("Data source", ["Upload a CSV", "Use 100 sample customers from the dataset"], horizontal=True)
    customers = None
    if source == "Upload a CSV":
        uploaded = st.file_uploader("Customer CSV", type=["csv"])
        if uploaded is None:
            st.stop()
        if uploaded.size > 50 * 1024 * 1024:
            st.error("File is larger than 50 MB. Please upload a smaller file.")
            st.stop()
        try:
            customers = pd.read_csv(io.BytesIO(uploaded.getvalue()))
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            st.error(f"Could not read the file as CSV: {exc}")
            st.stop()
    else:
        customers = get_raw_data().sample(100, random_state=7).drop(columns=[TARGET_COLUMN])

    try:
        results = predict_churn(customers, artifact=artifact, threshold=threshold,
                                low_upper=low_upper, high_lower=high_lower)
    except InputValidationError as exc:
        st.error(f"The file could not be scored. {exc}")
        st.stop()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers scored", f"{len(results):,}")
    m2.metric("Predicted to churn", f"{(results['predicted_churn'] == 'Yes').sum():,}")
    m3.metric("High risk", f"{(results['risk_category'] == 'High Risk').sum():,}")
    m4.metric("Average churn probability", pct(results["churn_probability"].mean()))

    f1, f2 = st.columns([2, 1])
    bands = f1.multiselect("Show risk bands", RISK_ORDER, default=RISK_ORDER)
    order = f2.selectbox("Sort by churn probability", ["Highest first", "Lowest first"])
    shown = results[results["risk_category"].isin(bands)].sort_values(
        "churn_probability", ascending=(order == "Lowest first"))

    st.dataframe(
        shown.assign(risk_category=shown["risk_category"].astype(str)),
        width="stretch", hide_index=True,
        column_config={
            ID_COLUMN: "Customer ID",
            "churn_probability": st.column_config.ProgressColumn(
                "Churn probability", min_value=0.0, max_value=1.0, format="%.3f"),
            "predicted_churn": "Predicted churn",
            "risk_category": "Risk category",
        },
    )
    st.download_button("Download predictions (CSV)", results.assign(
        risk_category=results["risk_category"].astype(str)).to_csv(index=False),
        "churn_predictions.csv", "text/csv", type="primary")
    st.caption("Only the customer ID and model outputs are shown and exported. No personal attributes.")


# ---------------------------------------------------------------------------
# Section E: Individual prediction
# ---------------------------------------------------------------------------
def page_individual_prediction(artifact, data, threshold, low_upper, high_lower):
    st.title("Individual Customer Prediction")
    st.caption("Enter a customer's details to estimate their churn risk.")

    def options(col):
        return sorted(data[col].dropna().unique().tolist())

    def mode(col):
        return data[col].mode().iloc[0]

    def select(col, label, container):
        opts = options(col)
        return container.selectbox(label, opts, index=opts.index(mode(col)))

    with st.form("customer_form"):
        st.markdown("**Account**")
        a1, a2, a3 = st.columns(3)
        tenure = a1.number_input("Tenure (months)", min_value=0, max_value=120, value=12, step=1)
        monthly = a2.number_input("Monthly charges ($)", min_value=0.0, max_value=500.0, value=70.0, step=0.5)
        total = a3.number_input("Total charges ($)", min_value=0.0, max_value=50000.0,
                                value=float(round(12 * 70.0, 2)), step=10.0,
                                help="Roughly tenure × monthly charges for most customers.")
        b1, b2, b3 = st.columns(3)
        contract = select("Contract", "Contract type", b1)
        payment = select("PaymentMethod", "Payment method", b2)
        internet = select("InternetService", "Internet service", b3)

        st.markdown("**Services and household**")
        c1, c2, c3, c4 = st.columns(4)
        tech = select("TechSupport", "Tech support", c1)
        security = select("OnlineSecurity", "Online security", c2)
        paperless = c3.checkbox("Paperless billing", value=mode("PaperlessBilling") == "Yes")
        senior = c4.checkbox("Senior citizen", value=False)
        d1, d2, _, _ = st.columns(4)
        partner = d1.checkbox("Has partner", value=mode("Partner") == "Yes")
        dependents = d2.checkbox("Has dependents", value=mode("Dependents") == "Yes")

        with st.expander("Other service details (defaults are the most common values)"):
            e1, e2, e3, e4 = st.columns(4)
            gender = select("gender", "Gender", e1)
            phone = select("PhoneService", "Phone service", e2)
            lines = select("MultipleLines", "Multiple lines", e3)
            backup = select("OnlineBackup", "Online backup", e4)
            g1, g2, g3, _ = st.columns(4)
            protection = select("DeviceProtection", "Device protection", g1)
            tv = select("StreamingTV", "Streaming TV", g2)
            movies = select("StreamingMovies", "Streaming movies", g3)

        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if not submitted:
        return

    # Consistency checks between related fields (warnings, not hard errors)
    issues = []
    if internet == "No" and any(v not in ("No internet service",) for v in (tech, security, backup, protection, tv, movies)):
        issues.append("Internet service is 'No', so the internet add-ons should be 'No internet service'.")
    if internet != "No" and "No internet service" in (tech, security, backup, protection, tv, movies):
        issues.append("An internet add-on says 'No internet service' but the customer has internet.")
    if phone == "No" and lines != "No phone service":
        issues.append("Phone service is 'No', so Multiple lines should be 'No phone service'.")
    expected_total = tenure * monthly
    if expected_total > 0 and not 0.5 <= total / expected_total <= 1.5:
        issues.append(f"Total charges (${total:,.2f}) is far from tenure × monthly charges "
                      f"(${tenure * monthly:,.2f}).")
    if tenure == 0 and total > monthly:
        issues.append("A customer with 0 months of tenure would normally have total charges of 0.")
    for issue in issues:
        st.warning(f"Check input: {issue} The prediction is still shown, but may be less reliable.")

    customer = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": int(senior), "Partner": "Yes" if partner else "No",
        "Dependents": "Yes" if dependents else "No", "tenure": tenure, "PhoneService": phone,
        "MultipleLines": lines, "InternetService": internet, "OnlineSecurity": security,
        "OnlineBackup": backup, "DeviceProtection": protection, "TechSupport": tech,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": "Yes" if paperless else "No", "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }])

    try:
        result = predict_churn(customer, artifact=artifact, threshold=threshold,
                               low_upper=low_upper, high_lower=high_lower).iloc[0]
    except InputValidationError as exc:
        st.error(str(exc))
        return

    prob, band = float(result["churn_probability"]), str(result["risk_category"])
    r1, r2, r3 = st.columns(3)
    r1.metric("Estimated churn probability", pct(prob))
    r2.metric("Risk category", band)
    r3.metric(f"Label at threshold {threshold:.2f}", "Likely to churn" if prob >= threshold else "Not flagged")

    base_rate = (data[TARGET_COLUMN] == "Yes").mean()
    comparison = "higher than" if prob > base_rate * 1.1 else "lower than" if prob < base_rate * 0.9 else "close to"
    st.markdown(
        f"The model estimates a **{pct(prob)}** probability that this customer churns, which is {comparison} "
        f"the overall churn rate of {pct(base_rate)} in the historical data. "
        f"This places the customer in the **{band}** band. It is a statistical estimate, not a "
        "certainty: many high-risk customers stay, and some low-risk customers leave."
    )

    explanation = explain_prediction(customer, artifact, reference=get_raw_data(), top_n=6)
    if explanation is None:
        st.caption("A factor-level explanation is only available for the linear model.")
        return
    explanation = explanation[~explanation["feature"].isin(EXPLANATION_EXCLUDED)]
    raising = explanation[explanation["contribution"] > 0.05].head(3)
    lowering = explanation[explanation["contribution"] < -0.05].head(3)

    st.markdown("**What moved this estimate, compared with an average customer**")
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("Raised the estimated risk:")
        if raising.empty:
            st.write("No strong factors.")
        for _, row in raising.iterrows():
            st.markdown(f"- **{row['feature']}** = {row['customer_value']}")
    with e2:
        st.markdown("Lowered the estimated risk:")
        if lowering.empty:
            st.write("No strong factors.")
        for _, row in lowering.iterrows():
            st.markdown(f"- **{row['feature']}** = {row['customer_value']}")
    st.caption("Based on the Logistic Regression coefficients. Monthly and total charges are left out of this "
               "list because they overlap heavily with tenure and services, which makes their individual "
               "effects misleading (see notebook 03). They still count towards the probability. These factors "
               "describe the model's reasoning, not proven causes of churn.")


# ---------------------------------------------------------------------------
# Retention insights
# ---------------------------------------------------------------------------
def page_insights(data, reports):
    st.title("Retention Insights")
    st.caption("Patterns supported by this dataset and model. Actions are suggestions to test, not proven interventions.")

    def rate(col, value, subset=None):
        df = data if subset is None else subset
        return churn_rate_by(df, col).loc[value, "churn_rate_pct"]

    internet_users = data[data["InternetService"] != "No"]
    top_features = reports["importance"]["feature"].head(4).tolist()
    insights = [
        ("Month-to-month customers churn far more",
         f"{rate('Contract', 'Month-to-month'):.1f}% vs {rate('Contract', 'One year'):.1f}% (one-year) and "
         f"{rate('Contract', 'Two year'):.1f}% (two-year)",
         "Offer incentives to move to longer contracts"),
        ("Churn is concentrated in the first year",
         f"{rate('tenure_group', '0-12 months'):.1f}% in months 0-12 vs {rate('tenure_group', '49-72 months'):.1f}% "
         "after 4+ years",
         "Strengthen onboarding and early check-ins for new customers"),
        ("Internet users without tech support churn more",
         f"{rate('TechSupport', 'No', internet_users):.1f}% without vs {rate('TechSupport', 'Yes', internet_users):.1f}% with",
         "Promote or trial tech support for high-risk customers without it"),
        ("Electronic-check payers churn more",
         f"{rate('PaymentMethod', 'Electronic check'):.1f}% vs "
         f"{rate('PaymentMethod', 'Credit card (automatic)'):.1f}% (credit card, automatic)",
         "Review payment friction; test incentives for automatic payment"),
        ("Fiber optic customers churn more",
         f"{rate('InternetService', 'Fiber optic'):.1f}% vs {rate('InternetService', 'DSL'):.1f}% for DSL",
         "Investigate fiber pricing and service quality (needs data not in this dataset)"),
    ]
    for title, evidence, action in insights:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.markdown(f"Evidence: {evidence}")
            st.markdown(f"Possible action to test: *{action}*")

    st.markdown(f"The model's most important inputs (permutation importance): **{', '.join(top_features)}**.")
    st.warning(
        "These are associations in historical data. Customers choose their contracts, services and payment "
        "methods, so the groups differ in ways the data does not capture. Whether any action reduces churn "
        "can only be shown by a controlled experiment, such as an A/B test of a retention offer."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    artifact, data, reports = load_everything()
    page, threshold, low_upper, high_lower = sidebar_settings(artifact)

    if page == "Overview":
        page_overview(artifact, data, reports, threshold, low_upper, high_lower)
    elif page == "Churn Analytics":
        page_analytics(data)
    elif page == "Model Performance":
        page_model_performance(artifact, reports, threshold)
    elif page == "Customer Risk Prediction":
        page_batch_prediction(artifact, threshold, low_upper, high_lower)
    elif page == "Individual Prediction":
        page_individual_prediction(artifact, data, threshold, low_upper, high_lower)
    else:
        page_insights(data, reports)


main()
