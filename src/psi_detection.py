
import pandas as pd
import numpy as np

# Load datasets
reference = pd.read_csv("data/reference/reference_data.csv")
production = pd.read_csv("data/production/production_data.csv")


def calculate_psi(expected, actual, buckets=10):
    """
    Calculate Population Stability Index (PSI)
    using reference-data quantile buckets.
    """

    # Create bucket boundaries using reference data
    breakpoints = np.unique(
        np.quantile(expected, np.linspace(0, 1, buckets + 1))
    )

    # Handle constant features
    if len(breakpoints) == 1:
        breakpoints = np.array([-np.inf, np.inf])
    else:
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf

    # Assign observations to the same buckets
    expected_bins = pd.cut(
        expected,
        bins=breakpoints,
        include_lowest=True
    )

    actual_bins = pd.cut(
        actual,
        bins=breakpoints,
        include_lowest=True
    )

    # Calculate proportions
    expected_percents = (
        pd.Series(expected_bins).value_counts(sort=False).sort_index().to_numpy()
    )

    actual_percents = (
        pd.Series(actual_bins).value_counts(sort=False).sort_index().to_numpy()
        / len(actual)
    )

    # Smooth zero proportions
    epsilon = 1e-6

    expected_percents = np.maximum(expected_percents, epsilon)
    actual_percents = np.maximum(actual_percents, epsilon)

    # Normalize after smoothing
    expected_percents /= expected_percents.sum()
    actual_percents /= actual_percents.sum()

    # Calculate PSI
    psi = np.sum(
        (actual_percents - expected_percents)
        * np.log(actual_percents / expected_percents)
    )

    return psi


# Calculate PSI for every feature
results = []

for column in reference.columns:

    psi_score = calculate_psi(
        reference[column].to_numpy(),
        production[column].to_numpy()
    )

    if psi_score < 0.10:
        status = "No significant change"
    elif psi_score < 0.25:
        status = "Moderate change"
    else:
        status = "Significant change"

    results.append({
        "Feature": column,
        "PSI Score": psi_score,
        "Status": status
    })


# Display results
results_df = pd.DataFrame(results)

print("POPULATION STABILITY INDEX RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "data/production/psi_drift_results.csv",
    index=False
)

print("\nPSI detection completed!")
