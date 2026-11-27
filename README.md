
<div align="center">

# Customer Intelligence Platform

### End-to-End Machine Learning for Customer Analytics

A predictive analytics platform combining unsupervised
customer segmentation, imbalanced classification,
regression, explainable AI and automated retention
recommendations.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=for-the-badge)
![Scikit Learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas)
![SHAP](https://img.shields.io/badge/Explainable_AI-SHAP-8B5CF6?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)
![Pytest](https://img.shields.io/badge/Testing-Pytest-059669?style=for-the-badge)

**Unsupervised Learning · Gradient Boosting ·
Feature Engineering · Predictive Analytics · Explainable AI**

[Overview](#overview) •
[Architecture](#system-architecture) •
[ML Methodology](#machine-learning-methodology) •
[Results](#model-performance) •
[Installation](#getting-started)

</div>

---

## Overview

Customer churn is a major challenge for subscription-based
businesses. However, predicting churn alone is insufficient
for determining an effective retention strategy.

A business must also understand customer behavior, projected
customer value and the relative priority of different
retention interventions.

This project combines multiple machine learning methodologies
into an integrated customer intelligence pipeline.

The system addresses four primary questions:

- What behavioral segments exist within the customer base?
- Which customers exhibit elevated churn risk?
- What is their projected 12-month customer value?
- Which customers should receive prioritized retention support?

The resulting workflow connects predictive modeling
with interpretable business decision support.

---

## Project Highlights

| Component | Implementation |
| :--- | :--- |
| Dataset | Telco Customer Churn |
| Customer records | 7,043 |
| Original dataset columns | 21 |
| Segmentation | K-Means clustering |
| Behavioral modeling | RFM analysis |
| Classification | XGBoost |
| Regression | XGBoost |
| Imbalance handling | Fold-specific class weighting |
| Cross-validation | 5-fold |
| Stacking feature | Out-of-fold churn predictions |
| Explainability | SHAP TreeExplainer |
| Recommendations | Six-cell priority matrix |
| Interface | Six-page Streamlit dashboard |
| Testing | Pytest |

---

## Recorded Model Results

| Metric | Result |
| :--- | ---: |
| Churn recall — cross-validation | 72.66% |
| Churn ROC-AUC — cross-validation | 0.8289 |
| Churn average precision — cross-validation | 0.6255 |
| LTV test R² | 0.5886 |
| LTV test MAE | 171.00 |
| LTV test RMSE | 246.24 |

These metrics are taken from saved notebook outputs
in the original implementation.

They have not been independently reproduced in this
imported repository.

The LTV target is simulated and should not be interpreted
as observed future customer revenue.

---

## System Architecture

```mermaid
flowchart TD
    A[Raw Telco Customer Dataset] --> B[Data Cleaning]
    B --> C[Behavioral Feature Engineering]
    C --> D[RFM Scoring]

    D --> E[K-Means Clustering]
    E --> F[Customer Segments]

    F --> G[XGBoost Churn Classifier]
    G --> H[Churn Risk Scores]

    G --> I[Out-of-Fold Predictions]
    I --> J[XGBoost LTV Regressor]

    F --> J
    J --> K[Predicted Customer Value]

    H --> L[Churn Risk x LTV Matrix]
    K --> L

    G --> M[SHAP Explainability]
    J --> M

    L --> N[Retention Recommendations]
    M --> O[Streamlit Analytics Dashboard]
    N --> O
```

The architecture separates data preparation,
feature engineering, predictive modeling,
interpretability and business decision logic.

---

## Dataset

The original implementation uses the Telco Customer Churn
dataset containing 7,043 customer records.

### Original Data Categories

| Category | Example Attributes |
| :--- | :--- |
| Customer demographics | Gender, SeniorCitizen |
| Account information | Tenure, Contract |
| Billing information | MonthlyCharges, TotalCharges |
| Services | InternetService, PhoneService |
| Customer outcome | Churn |

Original dataset:

[Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

### Synthetic Feature Disclosure

The raw dataset does not contain historical transaction
logs or observed future customer revenue.

Consequently, the implementation generates simulated
behavioral features and a synthetic 12-month LTV target.

Examples include:

- Average session duration.
- Days since last activity.
- Active days within a 90-day window.
- Monthly spending trend.

The synthetic behavioral feature generation uses existing
customer attributes and fixed-seed randomness without
directly conditioning those features on the churn label.

The synthetic LTV target is intentionally constructed
using the actual churn outcome.

This is a methodological demonstration and not evidence
of real-world future revenue forecasting accuracy.

---

## Machine Learning Methodology

### 1. Data Cleaning

The preprocessing pipeline converts TotalCharges into
a numeric representation and handles missing values.

The original documentation identifies 11 records with
blank TotalCharges values corresponding to customers
with zero tenure.

These values are imputed to zero rather than removing
the entire customer record.

---

## 2. RFM Feature Engineering

RFM analysis characterizes customer behavior using
three complementary dimensions.

| Component | Definition | Project Feature |
| :--- | :--- | :--- |
| Recency | Time since latest activity | Days since last activity |
| Frequency | Frequency of engagement | Active days in last 90 days |
| Monetary | Customer spending | MonthlyCharges |

Recency and frequency use simulated behavioral features.
Monetary uses an observed billing attribute.

Each dimension is transformed into a score between 1 and 5
using quantile-based scoring.

The resulting representation is:

$$
RFM_i = (R_i,F_i,M_i)
$$

Quantile scoring creates a common scale for comparing
customers across different behavioral dimensions.

A percentile-rank fallback handles cases where quantile
binning produces insufficient distinct groups.

---

## 3. Customer Segmentation

The system applies K-Means clustering to RFM scores.

K-Means partitions customers into clusters by minimizing
within-cluster squared distances.

$$
J =
\sum_{i=1}^{n}
\|x_i-\mu_{c_i}\|_2^2
$$

Where:

- x represents the customer's RFM feature vector.
- mu represents a cluster centroid.
- c represents the assigned cluster.

### Selecting the Number of Clusters

The implementation supports two evaluation approaches:

#### Elbow Method

Measures how within-cluster inertia changes as the
number of clusters increases.

#### Silhouette Score

Measures how closely a customer matches its assigned
cluster compared with neighboring clusters.

$$
s(i) =
\frac{b(i)-a(i)}
{\max(a(i),b(i))}
$$

Where:

- a(i) is the mean intra-cluster distance.
- b(i) is the mean distance to the nearest alternative cluster.

The search supports candidate values from k = 3 to k = 8.

The recorded modeling notebooks and dashboard use k = 5.

### Business-Oriented Segmentation

Clusters are mapped to predefined behavioral archetypes:

| Segment | General Interpretation |
| :--- | :--- |
| Champions | Strong engagement and customer value |
| Loyal Customers | Consistent customer activity |
| At Risk | Declining engagement |
| New / Low Engagement | Limited established activity |
| Lost | Weak recent engagement |

Cluster naming is based on proximity between cluster
profiles and predefined RFM archetypes.

Ambiguous matches are flagged rather than treated as
certain business classifications.

---

## 4. Customer Churn Classification

Customer churn prediction is formulated as a binary
classification problem.

| Label | Meaning |
| :--- | :--- |
| 0 | Customer retained |
| 1 | Customer churned |

The classifier uses XGBoost, a gradient-boosted decision
tree algorithm that combines multiple weak learners.

Conceptually:

$$
\hat{y}_i =
\sum_{t=1}^{T} f_t(x_i)
$$

For binary classification, the model transforms the
raw score into a logistic output.

### Handling Class Imbalance

The dataset contains approximately 26.5% churned
customers.

A model optimized solely for accuracy may perform
poorly on this minority class.

The implementation uses class weighting:

$$
w_+ =
\frac{N_{negative}}{N_{positive}}
$$

The weight is recalculated independently using each
training fold's class distribution.

This avoids deriving class weights from the held-out
fold's target distribution.

### Classifier Configuration

| Hyperparameter | Value |
| :--- | :--- |
| Number of estimators | 300 |
| Maximum tree depth | 4 |
| Learning rate | 0.05 |
| Subsample | 0.8 |
| Column subsample | 0.8 |
| Tree method | hist |
| Native categorical features | Enabled |
| Evaluation metric | aucpr |
| Random state | 42 |

### Risk Threshold

The model uses a score threshold of 0.5 to distinguish
high-risk and low-risk customers.

Because class weighting can affect probability calibration,
the predicted scores should be treated as prioritization
signals rather than calibrated event probabilities.

---

## 5. Customer Lifetime Value Regression

The LTV model estimates a simulated measure of projected
12-month customer revenue.

The synthetic target follows the approximate structure:

$$
LTV_{12m} =
12 \times MonthlyCharges
\times RetentionMultiplier
+
\epsilon
$$

The retention multiplier depends partly on observed
churn outcomes and spending behavior.

The target is clipped to nonnegative values.

An XGBoost regressor is trained to predict this
synthetic target.

### Why Regression?

Churn classification identifies whether a customer
may leave.

LTV regression estimates a continuous customer-value
measure, allowing the system to prioritize customers
with potentially different economic importance.

The model demonstrates regression methodology on
a simulated target rather than validating real-world LTV.

---

## 6. Out-of-Fold Churn Predictions

The LTV model incorporates churn model outputs as an
additional predictive feature.

Directly using in-sample churn predictions could introduce
overly optimistic information into downstream training.

The original LTV notebook generates out-of-fold churn
predictions using stratified 5-fold cross-validation.

```mermaid
flowchart TD
    A[Customer Dataset] --> B[Stratified 5-Fold Split]

    B --> C[Train Churn Classifier on 4 Folds]
    C --> D[Predict Held-Out Fold]

    D --> E[Repeat for All Folds]
    E --> F[Out-of-Fold Churn Scores]

    F --> G[Combine With Customer Features]
    G --> H[XGBoost LTV Regressor]
    H --> I[Predicted Customer Value]
```

Each customer's out-of-fold churn prediction is generated
by a classifier that did not directly train on that row.

The ground-truth churn label is excluded from the
LTV regressor's input features.

The synthetic LTV target and its derived tier are
also excluded from predictor features.

### Evaluation Caveat

RFM scoring and segmentation are performed on the
full dataset before the modeling splits.

In addition, the out-of-fold churn predictions are
constructed before the downstream LTV evaluation splits.

Therefore, the complete evaluation should not be
described as strictly leakage-free.

A stronger implementation would fit data-dependent
preprocessing within each training fold and use nested
cross-fitting for the downstream regression evaluation.

---

## Model Performance

### Churn Classification

The original notebook records the following
five-fold cross-validation results.

| Fold | Recall | ROC-AUC | Average Precision |
| ---: | ---: | ---: | ---: |
| 1 | 0.7433 | 0.8370 | 0.6292 |
| 2 | 0.7460 | 0.8334 | 0.6367 |
| 3 | 0.7299 | 0.8359 | 0.6311 |
| 4 | 0.6702 | 0.8093 | 0.5980 |
| 5 | 0.7433 | 0.8289 | 0.6326 |
| Mean | 0.7266 | 0.8289 | 0.6255 |

### Recorded Test-Set Results

| Metric | Value |
| :--- | ---: |
| Recall | 0.7246 |
| ROC-AUC | 0.8264 |
| Average Precision | 0.6320 |
| Test records | 1,409 |

Average precision is labeled PR-AUC in the original
implementation and is computed using
average_precision_score.

### Recall

$$
Recall =
\frac{TP}{TP+FN}
$$

Recall measures the fraction of actual churners
identified by the classifier.

This metric is particularly relevant when missing
a churn-risk customer has meaningful business costs.

### ROC-AUC

Measures the model's ability to rank positive
examples above negative examples across thresholds.

### Average Precision

Summarizes precision-recall performance and is
particularly useful for imbalanced classification.

---

## LTV Regression Performance

| Metric | 5-Fold CV Mean | Test Set |
| :--- | ---: | ---: |
| MAE | 175.80 | 171.00 |
| RMSE | 251.19 | 246.24 |
| R² | 0.574 | 0.589 |
| MAPE | 83.3% | 83.9% |

### Mean Absolute Error

$$
MAE =
\frac{1}{n}
\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

### Root Mean Squared Error

$$
RMSE =
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}
$$

### Coefficient of Determination

$$
R^2 =
1 -
\frac{
\sum_i(y_i-\hat{y}_i)^2
}{
\sum_i(y_i-\bar{y})^2
}
$$

The recorded R² indicates that the regressor explains
approximately 59% of the variation in the simulated
target on the recorded test split.

The high MAPE indicates substantial relative prediction
error and should not be omitted when assessing the model.

All results require independent reproduction.

---

## Explainable AI with SHAP

The project uses SHAP TreeExplainer to investigate
the contributions of input features to model predictions.

The explanation framework represents model output
as a baseline plus feature contributions:

$$
f(x) =
\phi_0 + \sum_{j=1}^{d}\phi_j
$$

### Global Explainability

Global feature importance is obtained using
mean absolute SHAP values.

$$
I_j =
\frac{1}{n}
\sum_{i=1}^{n}|\phi_{ij}|
$$

This helps identify features that contribute strongly
to predictions across customers.

### Local Explainability

Customer-level explanations investigate why an
individual customer receives a particular model score.

The implementation supports:

- Global feature importance.
- Individual feature contributions.
- Customer-level waterfall explanations.
- Natural-language interpretation of model drivers.

SHAP explanations describe model behavior and
should not be interpreted as evidence of causality.

---

## Customer Retention Recommendation Engine

Predictive scores are transformed into actionable
categories using a six-cell decision matrix.

### LTV Tier Assignment

| Tier | Percentile |
| :--- | :--- |
| High | At or above the 75th percentile |
| Medium | 50th to below the 75th percentile |
| Low | Below the 50th percentile |

### Churn Risk × LTV Priority Matrix

| Churn Risk | LTV Tier | Priority | Recommended Action |
| :--- | :--- | :--- | :--- |
| High | High | Save Immediately | Priority retention outreach |
| High | Medium | Targeted Retention | Selective retention offers |
| High | Low | Low Priority | Minimal intervention |
| Low | High | Maintain Loyalty | Loyalty rewards and upselling |
| Low | Medium | Grow Engagement | Engagement initiatives |
| Low | Low | Monitor | Monitor customer behavior |

The recommendation module is a deterministic
rule-based system rather than a separately trained
recommendation model.

The interventions are proposed business actions.
Their actual effectiveness has not been established
through causal evaluation or randomized experiments.

---

## Interactive Analytics Dashboard

The Streamlit application provides six dedicated
analytics pages.

| Page | Functionality |
| :--- | :--- |
| Executive Overview | Customer KPIs and priority distribution |
| Segments | RFM distributions and cluster profiles |
| Churn Prediction | Risk scores and model performance |
| LTV Prediction | Predicted values and customer tiers |
| SHAP Explainability | Global and individual explanations |
| Recommendations | Filterable retention priority matrix |

The dashboard loads saved XGBoost model artifacts
instead of retraining the models during navigation.

Streamlit caching is used for model loading and
data preparation.

The preprocessing and K-Means segmentation
pipeline is executed for dashboard scoring.

---

## Repository Structure

```
Customer-Intelligence-Platform/
│
├── app/
│   ├── streamlit_app.py
│   └── pages/
│       ├── 1_Executive_Overview.py
│       ├── 2_Segments.py
│       ├── 3_Churn_Prediction.py
│       ├── 4_LTV_Prediction.py
│       ├── 5_SHAP_Explainability.py
│       └── 6_Recommendations.py
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── segmentation.py
│   ├── churn_model.py
│   ├── ltv_model.py
│   ├── explainability.py
│   ├── recommendations.py
│   └── utils.py
│
├── notebooks/
├── models/
├── data/
├── reports/
├── tests/
│   ├── test_feature_engineering.py
│   └── test_recommendation.py
│
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

The churn and LTV modeling notebooks contain saved
experimental outputs.

Some other notebook files are currently placeholders.

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| Programming | Python 3.11+ |
| Data Processing | Pandas, NumPy |
| Unsupervised Learning | Scikit-learn, K-Means |
| Classification | XGBoost |
| Regression | XGBoost |
| Explainability | SHAP |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Model Serialization | Joblib |
| Testing | Pytest |
| Package Configuration | pyproject.toml |

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Raja-bibla/-Customer-Intelligence-Platform.git
cd ./-Customer-Intelligence-Platform
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
python -m pip install pytest jupyter
```

### 4. Prepare the Dataset

Obtain an authorized copy of the Telco Customer
Churn dataset.

The expected file location is:

```
data/raw/telco_customer_churn.csv
```

### 5. Prepare Model Artifacts

The dashboard expects the following trained models:

```
models/churn_model.joblib
models/ltv_model.joblib
```

Only load serialized Joblib model files from
trusted sources.

The original training workflows are available in:

```
notebooks/04_churn_modeling.ipynb
notebooks/05_ltv_modeling.ipynb
```

### 6. Run the Tests

```bash
python -m pytest
```

### 7. Launch the Dashboard

```bash
streamlit run app/streamlit_app.py
```

The installation instructions follow the current
repository configuration but have not been
independently executed.

---

## Design Decisions

### Why K-Means?

K-Means provides a straightforward mechanism for
grouping customers with similar RFM characteristics.

### Why XGBoost?

Gradient-boosted trees can model nonlinear
relationships and interactions within tabular data.

### Why Recall?

Missing customers who are likely to churn may
represent lost retention opportunities.

### Why Out-of-Fold Predictions?

Cross-fitted predictions reduce direct in-sample
prediction reuse in downstream model training.

### Why SHAP?

Predictive analytics becomes easier to inspect
when feature contributions are available at both
global and individual-customer levels.

### Why Combine Churn and LTV?

Risk and customer value represent different
dimensions of retention prioritization.

Combining them supports more differentiated
decision-making than churn scores alone.

---

## Testing Strategy

The repository includes unit test files covering:

- Feature engineering.
- RFM scoring.
- Synthetic feature generation.
- LTV tier assignment.
- Recommendation rules.

The test suite has not been independently executed
during repository review.

---

## Current Limitations

- Behavioral features are partially simulated.
- LTV is a synthetic target, not observed future revenue.
- Churn scores are not probability-calibrated.
- Preprocessing is not fully isolated within CV folds.
- Downstream evaluation requires nested cross-fitting.
- The LTV model reports substantial relative error.
- Retention recommendations are rule-based.
- Intervention profitability has not been established.
- Generalization to other customer populations is unverified.
- Some notebook files are placeholders.
- Independent benchmark reproduction is required.
- Dependency versions are not fully pinned.

---

## Future Roadmap

### Machine Learning Improvements

- [ ] Reproduce the original model benchmarks.
- [ ] Establish fully fold-isolated preprocessing.
- [ ] Implement nested cross-validation.
- [ ] Calibrate churn probabilities.
- [ ] Evaluate Brier score and calibration curves.
- [ ] Compare Logistic Regression, Random Forest and XGBoost.
- [ ] Perform hyperparameter optimization.
- [ ] Evaluate clustering stability.
- [ ] Conduct feature ablation experiments.

### Customer Analytics

- [ ] Introduce observed transactional data.
- [ ] Evaluate real future customer revenue.
- [ ] Explore BG/NBD and Gamma-Gamma models.
- [ ] Investigate survival analysis for churn timing.
- [ ] Evaluate retention interventions using uplift modeling.

### ML Engineering

- [ ] Add experiment tracking with MLflow.
- [ ] Introduce reproducible dependency versions.
- [ ] Implement automated model evaluation.
- [ ] Add model drift monitoring.
- [ ] Create an inference API.
- [ ] Containerize the application with Docker.
- [ ] Introduce continuous integration for tests.

These are proposed extensions and are not presented
as completed implementation features.

---

## Original Project and Attribution

This repository contains an imported implementation
of the Customer Intelligence Platform.

Original source repository:

[Gautham118/Customer_Intelligence_Platform](https://github.com/Gautham118/Customer_Intelligence_Platform)

Credit for the original implementation, methodology,
trained artifacts and recorded experimental results
belongs to the original developers.

Dataset attribution:

[Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Reuse and redistribution are subject to the applicable
original licenses and copyright holders' permissions.

---

<div align="center">

### From Customer Data to Predictive Intelligence

**Machine Learning · Data Science · Explainable AI ·
Customer Analytics · Decision Intelligence**

</div>
