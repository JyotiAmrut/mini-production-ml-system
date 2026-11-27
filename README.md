
# Mini Production ML System — Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.12.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115.6-green)
![Model Version](https://img.shields.io/badge/Model-1.0.0-blue)
![Tests](https://img.shields.io/badge/Tests-78%20Passed-brightgreen)

## 1. Project Overview

This project implements an end-to-end, production-oriented machine
learning prototype for customer churn prediction in the
telecommunications industry.

The system covers the complete machine learning lifecycle:

- Automated data acquisition and ingestion
- Data quality validation and preprocessing
- Exploratory data analysis
- Leakage-free data splitting
- Baseline model development
- Hyperparameter and decision threshold optimization
- Independent model evaluation
- Model serialization and integrity verification
- REST API-based inference
- Automated testing and latency benchmarking
- Robustness and data drift assessment
- Monitoring and fallback decision policies

The objective is to identify customers with elevated churn risk
and support targeted retention decisions.

## 2. Business Problem

Customer churn negatively affects recurring revenue and customer
lifetime value. Identifying high-risk customers can help retention
teams prioritize their interventions.

### Problem formulation

| Component | Definition |
|---|---|
| ML task | Binary classification |
| Prediction unit | Individual customer |
| Target | Churn |
| Positive class | Churn = 1 |
| Negative class | Churn = 0 |
| Primary ranking metric | Average Precision |
| Operational objective | Maximize recall subject to minimum 60% validation precision |
| Intended application | Customer retention prioritization |

The minimum precision requirement is an assumed business
constraint for this prototype.

The dataset is cross-sectional and does not provide sufficient
timestamps to establish a prospective prediction horizon.

## 3. Dataset

Source: IBM Telco Customer Churn Dataset

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

| Dataset characteristic | Value |
|---|---:|
| Customer records | 7,043 |
| Original columns | 21 |
| Model input features | 19 |
| Numerical features | 3 |
| Categorical features | 16 |
| Churn customers | 1,869 |
| Non-churn customers | 5,174 |
| Churn rate | 26.54% |

The dataset is downloaded programmatically using KaggleHub.

Raw and processed customer datasets are excluded from this
repository and must be generated locally.

### Data quality treatment

- Validated required columns and categorical values.
- Checked missing values and duplicate customer identifiers.
- Identified 11 blank TotalCharges values for zero-tenure customers.
- Replaced these values with zero based on an explicit business assumption.
- Excluded customerID from model inputs.
- Encoded the target as a binary variable.

### Data splitting

A stratified split was performed using random seed 42.

| Dataset | Records | Churn records | Churn rate |
|---|---:|---:|---:|
| Training | 4,930 | 1,308 | 26.53% |
| Validation | 1,056 | 280 | 26.52% |
| Test | 1,057 | 281 | 26.58% |

Preprocessing and model fitting were restricted to training data.
Validation data was used for model and threshold selection.
Test data was reserved for final evaluation.

## 4. System Architecture

```mermaid
flowchart TD
    A[Kaggle Dataset] --> B[Data Ingestion]
    B --> C[Data Quality and Cleaning]
    C --> D[Stratified Data Split]
    D --> E[Training Data]
    D --> F[Validation Data]
    D --> G[Independent Test Data]
    E --> H[Preprocessing and Model Training]
    H --> I[Cross-Validation and Tuning]
    I --> J[Model and Threshold Selection]
    F --> J
    J --> K[Final Model Evaluation]
    G --> K
    K --> L[Serialized Pipeline and Metadata]
    L --> M[FastAPI Inference Service]
    M --> N[Schema Validation and Prediction]
    M --> O[Testing and Benchmarking]
    E --> P[Drift Reference Population]
    L --> Q[Offline Drift Assessment]
    P --> Q
    O --> R[Monitoring Decision Engine]
    Q --> R
    R --> S[Operational Recommendations]
```

The architecture separates model training, inference and
monitoring into independent components.

## 5. Repository Structure

```text
mini-production-ml-system/
├── artifacts/
├── data/
│   ├── raw/
│   └── processed/
├── monitoring/
│   ├── drift_monitor.py
│   └── monitoring_policy.py
├── reports/
│   ├── figures/
│   └── metrics/
├── serving/
│   ├── app.py
│   ├── schemas.py
│   ├── benchmark.py
│   └── robustness.py
├── src/
│   ├── download_data.py
│   ├── data_pipeline.py
│   ├── data_quality.py
│   ├── schema_validation.py
│   ├── numerical_validation.py
│   ├── data_cleaning.py
│   ├── data_split.py
│   ├── eda_numerical.py
│   ├── eda_categorical.py
│   ├── eda_numerical_churn.py
│   ├── eda_correlation.py
│   ├── preprocessing.py
│   ├── train_baseline.py
│   ├── train_random_forest.py
│   ├── hyperparameter_tuning.py
│   ├── threshold_optimization.py
│   ├── model_selection.py
│   ├── evaluate.py
│   ├── train.py
│   └── validate_environment.py
├── tests/
│   ├── run_tests.py
│   ├── test_inference.py
│   └── test_schemas.py
├── .gitignore
├── requirements.txt
└── README.md
```

Generated datasets, serialized models and intermediate reports
are created locally during execution.

## 6. Environment Setup

### Validated environment

- Python 3.12.10
- macOS
- scikit-learn 1.5.2
- NumPy 1.26.4
- pandas 2.2.3
- FastAPI 0.115.6
- Uvicorn 0.34.0
- Pydantic 2.10.4
- Joblib 1.4.2
- pytest 8.3.4

All dependency versions are pinned in requirements.txt.

Download or clone this repository and navigate to its root
directory before executing the following commands.

### Create a virtual environment

```bash
python -m venv .venv
```

macOS or Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
```

### Validate the environment

```bash
python src/validate_environment.py
```

The project was empirically validated on macOS.
Platform-specific dependency markers are provided to improve
portability, but Windows and Linux have not been independently
tested.

## 7. Reproduce the Machine Learning Pipeline

Execute the following commands sequentially from the project root.

### 7.1 Data acquisition and quality validation

```bash
python src/download_data.py
python src/data_pipeline.py
python src/data_quality.py
python src/schema_validation.py
python src/numerical_validation.py
python src/data_cleaning.py
python src/data_split.py
```

Internet access is required for the initial dataset download.

### 7.2 Exploratory data analysis

```bash
python src/eda_numerical.py
python src/eda_categorical.py
python src/eda_numerical_churn.py
python src/eda_correlation.py
```

Exploratory analysis is performed using training data.

### 7.3 Preprocessing and baseline modelling

```bash
python src/preprocessing.py
python src/train_baseline.py
python src/train_random_forest.py
```

The preprocessing pipeline includes:

- Median imputation for numerical variables.
- Most-frequent imputation for categorical variables.
- One-hot encoding with unknown-category handling.
- Numerical standardization for Logistic Regression.
- Unscaled numerical inputs for Random Forest.

Preprocessing transforms 19 original features into 46 model
features.

### 7.4 Hyperparameter and threshold optimization

```bash
python src/hyperparameter_tuning.py
python src/threshold_optimization.py
python src/model_selection.py
```

Hyperparameter optimization uses five-fold stratified
cross-validation on training data.

Average Precision is the primary optimization metric.
Decision threshold optimization uses validation data only.

### 7.5 Final evaluation and model serialization

```bash
python src/evaluate.py
python src/train.py
```

The fitted preprocessing and classification pipeline is serialized
using Joblib.

Generated artifacts:

```text
artifacts/churn_pipeline.joblib
artifacts/model_metadata.json
```

The artifacts include model versioning, feature schema, decision
threshold, runtime versions and SHA-256 integrity verification.

Serialized artifacts are intentionally excluded from version
control and must be regenerated locally.

Only trusted serialized artifacts should be loaded.

## 8. Model Selection and Evaluation

### Candidate models

- Dummy Classifier
- Logistic Regression
- Class-weighted Logistic Regression
- Random Forest
- Class-weighted Random Forest
- Hyperparameter-tuned Logistic Regression
- Hyperparameter-tuned Random Forest

### Selected model

| Parameter | Value |
|---|---|
| Algorithm | Random Forest |
| Model version | 1.0.0 |
| Number of trees | 200 |
| Maximum depth | 10 |
| Minimum samples per leaf | 30 |
| Minimum samples per split | 10 |
| Maximum features | sqrt |
| Bootstrap | True |
| Class weight | None |
| Random state | 42 |
| Decision threshold | 0.411424143936983 |

The final model was selected based on validation recall subject
to a minimum precision of 60%.

The tuned Random Forest provided a marginal improvement over
the tuned Logistic Regression under this selection criterion.
This difference has not been established as statistically
significant.

### Final model performance

| Metric | Validation | Independent test |
|---|---:|---:|
| Accuracy | 0.7936 | 0.7985 |
| Precision | 0.6013 | 0.6308 |
| Recall | 0.6571 | 0.5836 |
| F1 Score | 0.6280 | 0.6063 |
| Macro F1 | 0.7426 | 0.7354 |
| ROC-AUC | 0.8470 | 0.8399 |
| Average Precision | 0.6363 | 0.6661 |

### Test confusion matrix

| Actual / Predicted | Non-Churn | Churn |
|---|---:|---:|
| Non-Churn | 680 | 96 |
| Churn | 117 | 164 |

![Test confusion matrix](reports/figures/final_test_confusion_matrix.png)

![ROC curve](reports/figures/final_roc_curve.png)

![Precision-recall curve](reports/figures/final_precision_recall_curve.png)

### Business interpretation

- 260 of 1,057 test customers were flagged for retention.
- 164 flagged customers were actual churn customers.
- Test precision was 63.08%.
- Test recall was 58.36%.
- Targeting lift was approximately 2.37 times the random baseline.
- The model missed 117 actual churn customers.

The results demonstrate targeting potential, not proven retention
effectiveness or realized financial savings.

## 9. Inference Service

Start the FastAPI service:

```bash
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Service information |
| GET | /health | Model readiness |
| POST | /predict | Customer churn prediction |
| GET | /docs | Interactive API documentation |

### Health check

```bash
curl http://127.0.0.1:8000/health
```

### Prediction request

The following example uses a synthetic customer profile.

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
-H "Content-Type: application/json" \
-d '{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 5,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.5,
  "TotalCharges": 427.5
}'
```

Expected prediction fields include:

- model_version
- churn_score
- prediction
- prediction_label
- decision_threshold
- inference_time_ms

The synthetic reference customer produces a churn score of
approximately 0.6939 and a Churn classification.

Inference latency varies between executions and environments.

### Error handling

| HTTP status | Meaning |
|---|---|
| 200 | Successful request |
| 422 | Invalid request or schema violation |
| 500 | Internal inference failure |
| 503 | Model unavailable |

The service does not return a fabricated default prediction when
the model is unavailable.

## 10. Automated Testing

After generating the model artifacts, execute:

```bash
python -m tests.run_tests
```

The automated test suite covers request schema validation,
prediction consistency, model integrity and inference error
handling.

| Metric | Result |
|---|---:|
| Tests executed | 78 |
| Tests passed | 78 |
| Tests failed | 0 |
| Pass rate | 100% |

## 11. Inference Performance

Keep the FastAPI server running and open another terminal.

Activate the virtual environment and execute:

```bash
python -m serving.benchmark
```

### Observed local HTTP performance

| Metric | Observed | Proposed target |
|---|---:|---:|
| p50 latency | 21.34 ms | < 50 ms |
| p95 latency | 38.75 ms | < 100 ms |
| p99 latency | 46.43 ms | < 200 ms |
| Successful requests | 100% | >= 99% |
| Throughput | 41.69 requests/sec | Informational |

![Inference latency](reports/figures/inference_latency_percentiles.png)

All proposed latency and reliability targets were satisfied in
the measured local benchmark.

The benchmark uses synthetic requests and a local inference
service. It does not establish production-scale capacity or
concurrent-load performance.

## 12. Robustness Assessment

With the inference server running, execute:

```bash
python -m serving.robustness
```

| Scenario category | Cases |
|---|---:|
| Reference request | 1 |
| Missing values | 6 |
| Unseen categories | 4 |
| Extreme valid values | 6 |
| Invalid requests | 8 |
| Malformed requests | 2 |
| Total | 27 |

All 27 scenarios produced their expected HTTP outcomes.

- Valid requests: 17
- Correctly rejected invalid requests: 10
- Classification changes: 1
- Sensitivity flags: 6
- Maximum absolute score change: approximately 0.2920

![Robustness assessment](reports/figures/robustness_score_sensitivity.png)

Functional robustness does not establish predictive accuracy
under distribution shift.

## 13. Data Drift Assessment

Execute:

```bash
python -m monitoring.drift_monitor
```

The drift assessment uses non-overlapping subsets of training
data to construct a reference population and a control population.

A simulated drift population is generated by introducing
controlled changes to numerical and categorical features.

### Monitoring methods

- Population Stability Index (PSI)
- Kolmogorov-Smirnov test
- Holm multiple-testing correction
- Missing-value rate monitoring
- Unseen-category rate monitoring
- Prediction score distribution monitoring

### PSI thresholds

| PSI | Severity |
|---|---|
| < 0.10 | Normal |
| 0.10 to < 0.25 | Warning |
| >= 0.25 | Critical |

### Observed simulated drift

| Feature | PSI | Severity |
|---|---:|---|
| tenure | 3.6441 | Critical |
| PaymentMethod | 1.8092 | Critical |
| MonthlyCharges | 1.4888 | Critical |
| TechSupport | 1.1620 | Critical |
| TotalCharges | 0.2853 | Critical |
| Contract | 0.1502 | Warning |
| Churn score | 0.1469 | Warning |

![Feature drift](reports/figures/drift_psi_comparison.png)

![Prediction drift](reports/figures/drift_prediction_distribution.png)

The simulated drift population exhibited an increased flagged
customer rate of approximately 32.85%, compared with 25.97%
in the reference population.

The simulation demonstrates monitoring functionality but does not
establish actual production drift or performance deterioration.

## 14. Monitoring and Fallback Strategy

After completing the automated tests, benchmark, robustness
assessment and drift assessment, execute:

```bash
python -m monitoring.monitoring_policy
```

### Monitoring results

| Scenario | Checks | Normal | Warning | Critical |
|---|---:|---:|---:|---:|
| Historical test evidence | 8 | 8 | 0 | 0 |
| Control population | 56 | 56 | 0 | 0 |
| Simulated drift | 56 | 46 | 3 | 7 |
| Total | 120 | 110 | 3 | 7 |

### Recommended operational actions

| Condition | Recommended action |
|---|---|
| Model unavailable | Defer prediction |
| Invalid input | Correct and resubmit request |
| Internal inference failure | Investigate sanitized error |
| Excessive missing values | Investigate data quality |
| Multiple unseen categories | Route for manual review |
| Critical population drift | Pause automated retention decisions |
| Confirmed model deterioration | Retrain and independently validate |
| Failed model release | Roll back to a verified compatible artifact, if available |

Monitoring decisions are evaluated offline.

Live alert delivery, automated fallback execution and scheduled
retraining are proposed production extensions.

Actual production precision and recall monitoring requires
observed churn outcomes.

## 15. Privacy and Security

The repository intentionally excludes(on Git only):

- Raw and processed customer datasets
- Serialized model artifacts
- Local model metadata
- Credentials, API keys and authentication files
- Virtual environments and runtime caches
- Personal and academic documents
- Detailed intermediate outputs not required for publication

Synthetic customer profiles are used for API testing.

The project includes request schema validation, artifact integrity
checks and sanitized API error responses.

The local API is a demonstration service and does not implement
production authentication, authorization, TLS termination or
rate limiting.

## 16. Limitations and Future Improvements

- Cross-sectional data limits prospective churn validation.
- The business precision constraint is an assumed requirement.
- The model misses a proportion of actual churn customers.
- Churn scores have not been separately calibrated.
- Unknown-category handling may reduce prediction reliability.
- Drift scenarios are simulated rather than observed in production.
- Latency results are specific to the tested local environment.
- Production-scale concurrent-load testing is not implemented.
- Live monitoring and automatic retraining are not enabled.
- Retention effectiveness requires controlled business experiments.

Future extensions include temporal validation, probability
calibration, fairness assessment, containerized deployment,
authenticated inference, centralized monitoring and controlled
model release management.

## 17. Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn |
| Statistical testing | SciPy |
| Visualization | Matplotlib, Seaborn |
| Model serialization | Joblib |
| API framework | FastAPI |
| Request validation | Pydantic |
| Application server | Uvicorn |
| Automated testing | pytest |
| HTTP benchmarking | HTTPX |
| Dataset acquisition | KaggleHub |
| Version control | Git |

## 18. Project Status

The local machine learning prototype, inference service,
automated testing, benchmarking, robustness assessment,
drift simulation and offline monitoring decision engine have
been implemented and evaluated.

This repository demonstrates a reproducible, production-oriented
machine learning workflow. It is not a live production deployment.
