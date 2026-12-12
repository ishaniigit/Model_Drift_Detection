
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

# Load datasets
reference = pd.read_csv("data/reference/reference_data.csv")
production = pd.read_csv("data/production/production_data.csv")

# Significance level
alpha = 0.05

print("KOLMOGOROV-SMIRNOV DRIFT DETECTION")
print("=" * 65)

results = []

# Step 1: Perform KS test on every feature
for column in reference.columns:

    statistic, p_value = ks_2samp(
        reference[column],
        production[column]
    )

    results.append({
        "Feature": column,
        "KS Statistic": statistic,
        "P-value": p_value
    })

# Convert results into DataFrame
results_df = pd.DataFrame(results)

# Step 2: Apply Benjamini-Hochberg correction
m = len(results_df)

# Sort p-values in ascending order
sorted_indices = np.argsort(results_df["P-value"].values)
sorted_p_values = results_df["P-value"].values[sorted_indices]

# Calculate adjusted p-values
ranks = np.arange(1, m + 1)

adjusted_sorted = sorted_p_values * m / ranks

# Ensure adjusted p-values are monotonically increasing
adjusted_sorted = np.minimum.accumulate(
    adjusted_sorted[::-1]
)[::-1]

# Cap adjusted p-values at 1
adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

# Restore original feature order
adjusted_p_values = np.empty(m)
adjusted_p_values[sorted_indices] = adjusted_sorted

results_df["Adjusted P-value"] = adjusted_p_values

# Step 3: Make drift decisions using adjusted p-values
results_df["Drift Detected"] = (
    results_df["Adjusted P-value"] < alpha
)

# Display results
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "data/production/ks_drift_results.csv",
    index=False
)

print("\nKS drift detection with BH correction completed!")
