
import pandas as pd
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np
def evaluate_model(y_true, predictions):
    mae = mean_absolute_error(y_true, predictions)
    rmse = np.sqrt(mean_squared_error(y_true, predictions))
    r2 = r2_score(y_true, predictions)
    return mae, rmse, r2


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


sampled_reference = reference.sample(
    n=3000,
    replace=True,
    random_state=42
)



sampled_indices = sampled_reference.index

y_reference = reference_labels.iloc[
    sampled_indices, 0
].reset_index(drop=True)


y_production = production_labels.iloc[:, 0]


reference_predictions = model.predict(sampled_reference)
production_predictions = model.predict(production)


reference_metrics = evaluate_model(
    y_reference,
    reference_predictions
)


production_metrics = evaluate_model(
    y_production,
    production_predictions
)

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


results.to_csv(
    "data/production/performance_results.csv",
    index=False
)

print("\nPerformance report saved successfully!")
