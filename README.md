# Customer Churn Prediction & Retention Analytics

## Project description

A telecommunications company loses recurring revenue when customers cancel their
subscriptions. This project builds a machine learning system that estimates each customer's
probability of churning. The retention team can then prioritise outreach to the customers
most at risk, and see which factors are associated with those predictions.

![Dashboard overview](docs/screenshots/01_overview.png)

## Features

- **Data cleaning:** data-quality audit, hidden blanks in `TotalCharges` found and fixed with a
  leakage-free rule, no rows dropped
- **Exploratory data analysis:** churn by tenure, contract, charges, internet service, support
  add-ons, payment method and demographics, with written interpretations
- **Feature engineering:** `ColumnTransformer` + `Pipeline` (imputation, scaling, one-hot
  encoding) fitted on training data only
- **Classification models:** Logistic Regression, Random Forest, HistGradientBoosting
- **Model comparison:** 5-fold stratified cross-validation on the training set, selection
  without touching the test set
- **Evaluation metrics:** accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC and
  precision-recall curves, threshold analysis
- **Churn probability prediction:** a reusable, validated prediction API (`src/predict.py`)
- **Customer risk segmentation:** configurable Low / Medium / High bands, checked against
  actual outcomes
- **Feature importance:** permutation importance plus Logistic Regression coefficients
- **Streamlit dashboard:** six pages with an adjustable threshold and risk bands
- **CSV prediction export:** batch upload and download of scored customers

## Dataset

- **Source:** [IBM Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers, 21 columns (demographics, services, account and billing details)
- **Target:** `Churn` (`Yes` = the customer left within the last month). It is encoded as 1/0 for modelling.

The dataset is **not committed** to this repository. See [Dataset setup](#dataset-setup).

## Tech stack

Python 3.11+, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Streamlit, Jupyter, pytest.

## Project architecture

```
customer-churn-prediction/
├── app/
│   └── streamlit_app.py          # dashboard (UI only; all logic lives in src/)
├── data/raw/                     # place the Telco CSV here (git-ignored)
├── docs/screenshots/             # dashboard screenshots used in this README
├── notebooks/
│   ├── 01_data_cleaning_and_eda.ipynb          # data-quality analysis + EDA
│   ├── 02_feature_engineering_and_modeling.ipynb  # pipeline, split, CV comparison, test evaluation
│   └── 03_model_evaluation_and_insights.ipynb     # thresholds, feature importance, risk bands, insights
├── src/
│   ├── utils.py                  # paths, schema constants, figure saving
│   ├── data_preprocessing.py     # loading, deterministic cleaning, data-quality helpers
│   ├── analytics.py              # churn-rate-by-segment helpers (EDA + dashboard)
│   ├── train.py                  # pipeline, split, cross-validation, selection, saving
│   ├── evaluate.py               # metrics, plots, threshold analysis, feature importance
│   ├── predict.py                # validated prediction API + risk categories (used by the dashboard)
│   └── download_data.py          # fetches the dataset or prints manual instructions
├── models/                       # best_model.joblib (created by training, git-ignored)
├── reports/
│   ├── figures/                  # charts saved by the notebooks and training
│   ├── model_metrics.json        # CV + test metrics for all models
│   ├── threshold_analysis.csv    # precision / recall / outreach volume per threshold (test set)
│   ├── feature_importance.csv    # permutation importance (test set)
│   ├── logistic_coefficients.csv # coefficients of the selected Logistic Regression
│   └── test_predictions.csv      # test-set probabilities for all models (no customer IDs)
├── tests/                        # 38 pytest tests (preprocessing, analytics, prediction, dashboard)
├── requirements.txt
├── pytest.ini
├── LICENSE
└── .gitignore
```

## Installation

**Windows (PowerShell)**

```powershell
git clone <your-repo-url> customer-churn-prediction
cd customer-churn-prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
git clone <your-repo-url> customer-churn-prediction
cd customer-churn-prediction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

All commands below use `python -m <tool>`, which works on every OS. On Windows, if Smart App
Control blocks compiled packages (`DLL load failed ... Application Control policy`), it must be
turned off, or the project run in WSL or GitHub Codespaces.

## Dataset setup

**Option A – script** (downloads IBM's public copy of the same file from GitHub):

```bash
python -m src.download_data
```

**Option B – manual:** download the dataset from Kaggle, unzip it, and place
`WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/raw/`.

## Quick start (full run from a clean setup)

```bash
python -m src.download_data      # 1. get the dataset
python -m src.train              # 2. train, compare and save models (~15 s)
python -m pytest                 # 3. run the tests (expect 38 passed)
python -m streamlit run app/streamlit_app.py   # 4. open the dashboard
```

The notebooks (`python -m notebook notebooks/`) walk through the analysis in order: 01 → 02 → 03.
Notebook 03 reads the files saved by step 2.

## Phase 1 data-quality findings

| Check | Result |
|---|---|
| Shape | 7,043 rows × 21 columns |
| Missing values (pandas `isna`) | 0, which is misleading: blanks are stored as text |
| `TotalCharges` dtype | text → converted to numeric |
| Unparseable `TotalCharges` | 11 blank strings, **all tenure 0** (not yet billed) → set to 0.0 |
| Exact duplicate rows / duplicate IDs | 0 / 0 |
| Identical profiles with different IDs | 22 (all tenure-1, month-to-month); kept as distinct customers |
| Impossible values (negative charges, bad labels) | none |
| Churn rate | **26.54%** (1,869 of 7,043), moderately imbalanced |
| Rows dropped | 0 |

**Why `TotalCharges` blanks become 0.0 rather than being imputed or dropped:** the only
affected customers have zero months of tenure, so 0.0 is their true billed amount. The rule is
applied row by row and uses no dataset statistics, so it introduces no data leakage. Any other
missing values (for example in uploaded files) will be handled by an imputer inside the model
pipeline, fitted on training data only.

## Model training

```bash
python -m src.train
```

This splits the data 80/20 (stratified, `random_state=42`) and runs 5-fold stratified
cross-validation on the training set for each model. It then selects a model from the CV
results, evaluates all models once on the held-out test set, and saves
`models/best_model.joblib` and `reports/model_metrics.json`. It takes about 15 seconds.

## Scoring customers

```bash
python -m src.predict                                            # scores the full dataset
python -m src.predict --input new_customers.csv --output preds.csv --threshold 0.4
```

The output has `customerID`, `churn_probability`, `predicted_churn` and `risk_category`, sorted
highest risk first. Input files need the original feature columns (`Churn` is optional). Missing
values are imputed by the saved pipeline, unseen categories are ignored, and missing columns or
non-numeric values raise a clear error.

From Python:

```python
from src.predict import predict_churn
predictions = predict_churn(customers_df, threshold=0.5, low_upper=0.30, high_lower=0.60)
```

## Running the dashboard

```bash
python -m streamlit run app/streamlit_app.py
```

It opens at http://localhost:8501. Run `python -m src.train` first. The sidebar sets the
classification threshold and the risk-band boundaries, and every page updates.

| Page | What it shows |
|---|---|
| **Overview** | KPI cards (customers, churn rate, predicted churners, high-risk count, model), risk-band distribution, test-set headline metrics |
| **Churn Analytics** | Churn distribution and churn rates by contract, tenure, internet service and monthly charges, with filters |
| **Model Performance** | CV and test metrics in separate tables, confusion matrix, ROC and PR curves, threshold table, feature importance |
| **Customer Risk Prediction** | CSV upload with validation, scored and sortable table, risk-band filter, CSV download |
| **Individual Prediction** | Form for one customer: probability, risk band, cautious plain-language explanation |
| **Retention Insights** | Patterns computed live from the data, with suggested actions to test |

| Batch prediction | Individual prediction |
|---|---|
| ![Batch prediction](docs/screenshots/04_batch_prediction.png) | ![Individual prediction](docs/screenshots/05_individual_prediction.png) |

| Churn analytics | Model performance |
|---|---|
| ![Churn analytics](docs/screenshots/02_churn_analytics.png) | ![Model performance](docs/screenshots/03_model_performance.png) |

Uploaded files are validated before scoring:
- **Missing columns:** the app lists exactly which columns are missing.
- **Text in numeric columns, or negative values:** the app shows a clear error.
- **Blank values:** filled in by the saved pipeline.
- **Unseen categories:** ignored instead of crashing.

Only the customer ID and model outputs are displayed and exported.

## Key EDA findings

These describe associations in historical data, not causes.

| Pattern | Highest-churn segment | Lowest-churn segment |
|---|---|---|
| Contract | Month-to-month **42.7%** | Two year **2.8%** |
| Tenure | 0–12 months **47.4%** | 49–72 months **9.5%** |
| Payment method | Electronic check **45.3%** | Credit card (auto) **15.2%** |
| Internet service | Fiber optic **41.9%** | No internet **7.4%** |
| Tech support (internet users) | No support **41.6%** | With support **15.2%** |
| Senior citizen | Yes **41.7%** | No **23.6%** |
| Monthly charges | $70–90 band **37.5%** | $18–35 band **11.2%** |

- Risk is concentrated among new, month-to-month customers. Within each tenure band,
  month-to-month customers still churn far more (e.g. 51.4% vs 10.5% in the first year).
- Monthly charges relate to churn non-linearly. Total charges mostly reflects tenure
  (correlation 0.83).
- The TechSupport gap is large among month-to-month customers (50.4% vs 30.7%) but nearly
  disappears for one-year contracts (14.7% vs 13.6%), so part of the raw gap reflects who buys support.

## Evaluation

Produced by `python -m src.train`. Test metrics use the default 0.50 threshold. The churn class is positive.

**5-fold cross-validation on the training set (mean ± std)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.802 ± 0.012 | 0.653 ± 0.026 | 0.543 ± 0.041 | **0.592** ± 0.030 | **0.846** ± 0.013 |
| Random Forest | 0.803 ± 0.012 | 0.674 ± 0.034 | 0.497 ± 0.023 | 0.572 ± 0.024 | 0.845 ± 0.009 |
| Gradient Boosting (HistGB) | 0.801 ± 0.008 | 0.659 ± 0.023 | 0.518 ± 0.026 | 0.580 ± 0.020 | 0.846 ± 0.009 |

**Held-out test set (1,409 customers, 374 churners)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg. precision |
|---|---|---|---|---|---|---|
| **Logistic Regression (selected)** | 0.805 | 0.657 | 0.559 | 0.604 | 0.842 | 0.634 |
| Random Forest | 0.798 | 0.656 | 0.505 | 0.571 | 0.842 | 0.649 |
| Gradient Boosting (HistGB) | 0.801 | 0.658 | 0.524 | 0.583 | 0.842 | 0.650 |

### Model selection rationale

The model was chosen from **cross-validation results only**; the test set was never used for selection.

1. **ROC-AUC first.** It measures how well a model ranks churners above non-churners, regardless
   of threshold. All three models scored within 0.002 of each other (0.845–0.846), well inside the
   fold-to-fold variation, so they count as tied.
2. **Then F1 and recall for the churn class.** Logistic Regression had the highest CV F1 (0.592)
   and CV recall (0.543), so it catches more churners at the default threshold.
3. **Then interpretability.** Logistic Regression is the simplest model, and its coefficients
   can be explained directly to a retention team.

Accuracy was not used to choose: at ~80% for every model, it is only ~7 points above the 73.5%
achieved by predicting "no churn" for everyone.

### Threshold analysis (selected model, test set, 374 churners)

| Threshold | Customers flagged | Churners caught (recall) | Precision | F1 |
|---|---|---|---|---|
| 0.30 | 543 | 282 (75.4%) | 0.519 | 0.615 |
| 0.40 | 440 | 250 (66.8%) | 0.568 | 0.614 |
| 0.50 | 318 | 209 (55.9%) | 0.657 | 0.604 |
| 0.60 | 209 | 150 (40.1%) | 0.718 | 0.515 |
| 0.70 | 93 | 69 (18.4%) | 0.742 | 0.296 |

A lower threshold catches more churners but adds more false alarms to the outreach list.
No business cost model was implemented, so no threshold is claimed to be optimal. The default
stays at 0.50, and the dashboard lets the user choose.

### Feature importance

Permutation importance on the test set (drop in ROC-AUC when a column is shuffled):
**tenure** (0.171) ≫ InternetService (0.038) ≈ Contract (0.034) ≈ MonthlyCharges (0.032) >
TotalCharges (0.014); every other column < 0.005. The Logistic Regression coefficients agree on
direction for tenure, contract type, internet type and paperless billing. The individual charge
coefficients are distorted by multicollinearity: monthly price overlaps the service columns, and
TotalCharges is roughly tenure × MonthlyCharges. These describe what the model relies on, not
what causes churn.

### Risk segmentation (test set)

| Predicted band | Rule | Customers | Actually churned |
|---|---|---|---|
| High Risk | p ≥ 0.60 | 209 | **71.8%** |
| Medium Risk | 0.30 ≤ p < 0.60 | 334 | **39.5%** |
| Low Risk | p < 0.30 | 866 | **10.6%** |

The High and Medium bands hold 38.5% of customers but 75.4% of all churners.

## Retention insights (suggestions, not proven interventions)

| Pattern (EDA + model) | Possible action to test |
|---|---|
| Month-to-month customers churn at 42.7% vs 2.8% on two-year contracts | Incentives to move to longer contracts |
| 47.4% churn in the first 12 months; tenure is the top model feature | Stronger onboarding for new customers |
| Internet users without tech support churn at 41.6% vs 15.2% | Promote or trial support add-ons for high-risk customers |
| Electronic-check payers churn at 45.3% vs 15–19% | Review payment friction; test auto-pay incentives |
| Fiber optic customers churn at 41.9% vs 19.0% for DSL | Investigate pricing and service quality (needs extra data) |

None of these actions has been tested. Showing that one reduces churn would require a
controlled experiment such as an A/B test.

## Limitations

- **Historical data:** the dataset is a fictional, historical sample published by IBM. It may
  not represent any real company's current customers.
- **Estimates, not guarantees:** about 28% of High-Risk test customers did not churn, and
  about 11% of Low-Risk ones did.
- **No causal claims:** the data shows associations, not causes. Customers choose their
  contracts, services and payment methods.
- **Interventions untested:** the project does not show that any retention action works.
- **Snapshot data:** there is a single snapshot with no dates, so no time-based validation was
  possible. Behaviour changes over time, so the model would need monitoring and retraining on new data.
- **Thresholds and bands are illustrative:** no cost model was used, so they are not optimised
  for business value.
- **In-sample scores in the dashboard:** whole-dataset counts there include customers the model
  was trained on, so they are slightly optimistic. The test-set figures are the honest measure.

## Future improvements

Not implemented. Possible next steps:

- **Cost-sensitive classification:** choose the threshold from the real cost of a missed
  churner versus an offer, and from team capacity.
- **More hyperparameter tuning:** e.g. `RandomizedSearchCV` on the training folds, plus
  probability calibration checks.
- **Model monitoring:** watch for data drift and performance decay on new customers.
- **Retraining:** a scheduled retraining pipeline as new labelled data arrives.
- **Experiments:** a real retention campaign with A/B testing to measure whether outreach
  changes churn.

## License

Code: MIT (see `LICENSE`). The dataset is subject to its source's terms and is not redistributed here.
