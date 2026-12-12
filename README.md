# ML Model Monitoring & Drift Detection Platform

A python based platform for monitoring machine learning models through data quality checks, data drift detection, and model performance evaluation.

The project explores how changes in incoming data can affect machine learning systems and how monitoring techniques can help identify these changes.

**Status:** Under development — preparing for community collaboration.

## Overview

Machine learning models are trained on historical datasets, but real-world data can change over time. These changes may cause a model's predictions to become less reliable.

This project implements a monitoring workflow to:

- Compare reference and production datasets.
- Identify numerical and categorical feature drift.
- Detect distribution changes using statistical methods.
- Check datasets for quality issues.
- Compare model performance across datasets.
- Visualize monitoring results through a Streamlit interface.

## Features

### 1. Data Quality Monitoring

Checks datasets for:

- Missing values.
- Duplicate records.
- Infinite values.
- Structural and data type inconsistencies.
- Reference and production dataset compatibility.

### 2. Data Drift Detection

The platform explores multiple statistical techniques:

| Technique | Purpose |
|---|---|
| Kolmogorov Smirnov (KS) test | Detects distribution differences in numerical features. |
| Population Stability Index (PSI) | Measures changes in feature distributions. |
| Categorical PSI | Measures distribution changes in categorical features. |
| Benjamini Hochberg correction | Adjusts numerical KS test results for multiple comparisons. |

PSI thresholds are configurable or heuristic indicators, not universal statistical rules.

### 3. Model Performance Monitoring

Supports comparing evaluation metrics between reference and production datasets.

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

Performance monitoring requires corresponding labels for the datasets being evaluated.

### 4. Interactive Dashboard

A Streamlit application allows users to upload reference and production CSV files, select features, run drift detection, inspect results, and visualize feature distributions.

## Experiments

The project currently explores two datasets.

### California Housing — Regression

- Dataset: California Housing dataset from scikit-learn.
- Model: Random Forest Regressor.
- Task: Predicting median house values.
- Monitoring: Numerical drift, data quality, and regression performance.
- Data simulation: Controlled feature shifts to study the behaviour of drift detection methods.

The production dataset is simulated. Its performance results should therefore be interpreted as experimental results rather than evidence of real-world production degradation.

### Bank Marketing — Classification

- Dataset: UCI Bank Marketing — `bank-additional-full.csv`.
- Model: Random Forest Classifier.
- Task: Predicting whether a client subscribes to a term deposit.
- Monitoring: Numerical and categorical drift, data quality, and classification performance.
- Evaluation: Reference validation and a separate production dataset.

The classification experiment excludes the `duration` feature to avoid target leakage when modelling predictions made before a marketing call.

The experiments use different evaluation setups, so their results should not be compared directly.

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

Generated datasets, model files, and monitoring reports are not all committed to the repository. Some are created by running the project scripts.

## Getting Started

### Prerequisites

- Python 3.10 or later (verify compatibility with the dependencies).
- Git.
- pip.

### 1. Clone the repository

```bash
git clone https://github.com/ishaniigit/Model_Drift_Detection.git
cd Model_Drift_Detection
```

### 2. Create a virtual environment

**Windows:**

```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the interactive dashboard

```bash
streamlit run app_upload.py
```

Upload a reference dataset and a production dataset in CSV format to explore the monitoring workflow.

## Running the Experiments

The repository contains separate scripts for the California Housing and Bank Marketing experiments.

### Bank Marketing

Prepare the datasets:

```bash
python src/prepare_bank_data.py
```

Generate the classification performance report:

```bash
python src/bank_marketing_performance.py
```

### California Housing

Train the baseline model:

```bash
python src/train.py
```

Generate production data:

```bash
python src/data_simulator.py
```

Run drift detection and performance monitoring using the corresponding scripts in `src/`.

**Note:** Run scripts from the project root directory. Scripts that depend on generated datasets or trained models must be run after their prerequisites have been generated.

## Testing

Run the monitoring engine tests using the test instructions provided in the repository. The test suite is under development.

## Current Limitations

- Experiments currently use public datasets and controlled data simulations.
- PSI thresholds are heuristic and may need domain-specific calibration.
- Statistical drift does not necessarily imply model performance degradation.
- Performance monitoring depends on the availability of ground-truth labels.
- Production monitoring with live data sources and automated alerting is not yet implemented.
- The dashboard and monitoring workflows are still evolving.

## Contributing

Community feedback, testing, documentation improvements, bug reports, and feature suggestions are welcome.

Potential areas for collaboration include:

- Additional drift detection methods.
- Improved categorical and numerical monitoring.
- Model performance monitoring.
- Dashboard improvements.
- Automated testing.
- Documentation and reproducibility.
- Real monitoring use cases.

Please open an issue to discuss a proposed change before beginning substantial work.

Contribution guidelines and licensing information will be added before the project formally opens for open-source contributions.

## License

A license has not yet been selected. Until a license is added, the repository should not be treated as an open-source project or assumed to grant permission to reuse, modify, or redistribute its code.

---

**Built as a learning and collaborative engineering project exploring machine learning model monitoring and reliability.**
