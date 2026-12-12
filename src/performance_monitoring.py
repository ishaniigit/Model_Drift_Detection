
import pandas as pd
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np

# Load model and datasets
model = joblib.load("models/baseline_model.joblib")

reference = pd.read_csv(
    "data/reference/reference_data.csv"
)

reference_labels = pd.read_csv(
    "data/reference/reference_labels.csv"
)

production = pd.read_csv(
    "data/production/production_data.csv"
)

production_labels = pd.read_csv(
    "data/production/production_labels.csv"
)

# Recreate the original sampled reference observations
sampled_reference = reference.sample(
    n=3000,
    replace=True,
    random_state=42
)

# Get corresponding labels
y_actual = production_labels.iloc[:, 0]

# Predictions on original, unmodified features
reference_predictions = model.predict(sampled_reference)

# Predictions on shifted production features
production_predictions = model.predict(production)

# Function to calculate performance metrics
def evaluate_model(y_true, predictions):

    mae = mean_absolute_error(y_true, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_true, predictions)
    )

    r2 = r2_score(y_true, predictions)

    return mae, rmse, r2


# Evaluate both sets against the same proxy labels
reference_metrics = evaluate_model(
    y_actual,
    reference_predictions
)

production_metrics = evaluate_model(
    y_actual,
    production_predictions
)

# Create comparison report
results = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R2"],
    "Reference Performance": reference_metrics,
    "Production Performance": production_metrics
})

results["Change"] = (
    results["Production Performance"]
    - results["Reference Performance"]
)

print("\nMODEL PERFORMANCE MONITORING")
print("=" * 65)
print(results.to_string(index=False))

# Save results
results.to_csv(
    "data/production/performance_results.csv",
    index=False
)

print("\nPerformance report saved successfully!")
