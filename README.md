# ML Model Monitoring & Drift Detection Platform

A python based platform for monitoring machine learning models through data quality checks, numerical and categorical drift detection, statistical testing, and model performance evaluation.

**Project status:** Under development — preparing for community collaboration.

## Overview

Machine learning models operate on data that can change over time. Changes in feature distributions may affect model reliability and predictive performance.

This project explores a monitoring workflow that compares reference and production datasets to identify data quality issues, distribution changes, and potential performance degradation.

## Features

### Data Quality Monitoring

- Missing value detection.
- Duplicate record detection.
- Infinite value detection.
- Schema consistency checks.
- Reference and production dataset comparison.

### Data Drift Detection

| Method | Purpose |
|---|---|
| Kolmogorov Smirnov (KS) test | Detects distribution differences in numerical features. |
| Population Stability Index (PSI) | Measures changes in feature distributions. |
| Categorical PSI | Measures distribution changes in categorical features. |
| Benjamini Hochberg correction | Adjusts numerical KS test results for multiple comparisons. |

PSI thresholds are heuristic indicators and may require domain specific calibration.

### Model Performance Monitoring

**Regression metrics**
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

**Classification metrics**
- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC

Performance evaluation requires corresponding labels for reference and production datasets.

### Interactive Dashboards

The project includes two Streamlit applications:

**1. Preconfigured monitoring dashboard — `app.py`**

Displays the California Housing experiment, including:
- Monitoring overview.
- Data quality metrics.
- Unified drift report.
- PSI visualization.
- Feature distribution comparison.
- Regression performance results.

Requires the experiment's generated CSV files.

**2. Upload-based dashboard — `app_upload.py`**

Allows users to:
- Upload reference and production CSV datasets.
- Select features for monitoring.
- Configure statistical significance settings.
- Run data quality and drift checks.
- Explore drift reports and visualizations.

## Experiments

### 1. California Housing — Regression

- Dataset: California Housing from scikit-learn.
- Model: Random Forest Regressor.
- Task: Predict median house values.
- Monitoring: Numerical drift, data quality and regression performance.
- Simulation: Controlled feature distribution changes.

The production simulator introduces controlled shifts in selected features to study how drift detection methods respond.

Production labels are proxy labels inherited from the original dataset. Therefore, the performance comparison is experimental and should not be interpreted as evidence of actual production degradation.

### 2. Bank Marketing — Classification

- Dataset: UCI Bank Marketing — `bank-additional-full.csv`.
- Model: Random Forest Classifier.
- Task: Predict whether a client subscribes to a term deposit.
- Monitoring: Numerical and categorical drift, data quality and classification performance.

The classification pipeline includes:
- Median imputation for numerical features.
- Most frequent imputation for categorical features.
- One hot encoding.
- Random Forest classification.
- Stratified reference validation.

The `duration` feature is excluded because it is only known after the call and could introduce target leakage in a precall prediction task.

Reference validation and production performance use different evaluation datasets. Performance differences should not automatically be attributed to data drift.

## Project Structure

```text
Model_Drift_Detection/
│
├── app.py
├── app_upload.py
├── requirements.txt
├── test_engine.py
│
├── data/
│   ├── raw/
│   ├── reference/
│   ├── production/
│   └── bank_marketing/
│
├── models/
│
└── src/
    ├── train.py
    ├── explore_data.py
    ├── data_simulator.py
    ├── drift_detection.py
    ├── psi_detection.py
    ├── unified_drift_report.py
    ├── visualize_drift.py
    ├── generate_production_labels.py
    ├── performance_monitoring.py
    ├── data_quality.py
    ├── monitoring_engine.py
    ├── prepare_bank_data.py
    └── bank_marketing_performance.py
```

Generated datasets, reports and trained model files are not all stored in Git. They are produced locally by the experiment scripts.

## Getting Started

### Prerequisites

- Python 3.10 or later (compatibility with other versions has not yet been verified).
- Git.
- pip.

### 1. Clone the repository

```bash
git clone https://github.com/ishaniigit/Model_Drift_Detection.git
cd Model_Drift_Detection
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Running the Dashboards

### Upload-based dashboard

```bash
streamlit run app_upload.py
```

Upload your reference and production CSV files through the application.

### California Housing dashboard

```bash
streamlit run app.py
```

This dashboard requires the previously generated California Housing experiment files under `data/reference/` and `data/production/`.

## Running the Experiments

### California Housing

Run scripts from the project root directory.

1. Train the baseline model and generate reference data:

```bash
python src/train.py
```

2. Generate simulated production data:

```bash
python src/data_simulator.py
```

3. Generate production labels:

```bash
python src/generate_production_labels.py
```

4. Run drift detection, PSI calculation, unified reporting and performance monitoring using the corresponding scripts:

```bash
python src/drift_detection.py
python src/psi_detection.py
python src/unified_drift_report.py
python src/performance_monitoring.py
```

Generate visualizations using:

```bash
python src/visualize_drift.py
```

### Bank Marketing

Download the UCI Bank Marketing `bank-additional-full.csv` dataset and place it inside:

```text
data/raw/bank-additional-full.csv
```

Prepare reference and production datasets:

```bash
python src/prepare_bank_data.py
```

Train and evaluate the classification model:

```bash
python src/bank_marketing_performance.py
```

The generated datasets and performance report are saved under `data/bank_marketing/`.

## Testing

The current monitoring engine smoke test can be executed with:

```bash
python test_engine.py
```

It loads the California Housing reference and production datasets, performs data quality checks, runs drift detection, and prints the monitoring report.

This is currently an execution-based smoke test rather than a comprehensive automated unit-test suite.

## Current Limitations

- Experiments use public datasets and controlled simulations.
- PSI thresholds are heuristic and may need domain specific calibration.
- Statistical drift does not necessarily imply model performance degradation.
- Performance monitoring requires ground truth labels.
- California Housing production labels are proxy labels.
- The Bank Marketing experiment uses a separate production holdout and reference validation split.
- Live production data integration, automated alerting and continuous monitoring are not yet implemented.
- Testing coverage is still being expanded.

## Contributing

Community feedback, testing, documentation improvements, bug reports and feature suggestions are welcome.

Potential areas for collaboration:

- Additional statistical drift detection methods.
- Improved categorical and numerical monitoring.
- Model performance monitoring.
- Dashboard enhancements.
- Automated testing.
- Documentation and reproducibility.
- Real monitoring use cases.

Please open an issue to discuss substantial changes before submitting a pull request.


## License

No open-source license has been selected yet. Until a license is added, the repository should not be assumed to grant permission to reuse, modify or redistribute its code.

---

Built as a collaborative engineering project exploring machine learning model monitoring and reliability.
