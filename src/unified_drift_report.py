
import pandas as pd

# Load the existing drift detection results
ks_results = pd.read_csv(
    "data/production/ks_drift_results.csv"
)

psi_results = pd.read_csv(
    "data/production/psi_drift_results.csv"
)

# Rename columns to make the report clearer
ks_results = ks_results.rename(columns={
    "Drift Detected": "KS Drift Detected",
    "P-value": "KS P-value",
    "Adjusted P-value": "KS Adjusted P-value"
})

psi_results = psi_results.rename(columns={
    "Status": "PSI Status"
})

# Keep only the relevant columns
ks_results = ks_results[
    [
        "Feature",
        "KS Statistic",
        "KS P-value",
        "KS Adjusted P-value",
        "KS Drift Detected"
    ]
]

psi_results = psi_results[
    ["Feature", "PSI Score", "PSI Status"]
]

# Combine both reports using Feature as the common column
report = pd.merge(
    ks_results,
    psi_results,
    on="Feature",
    how="inner"
)

# Compare the decisions made by both methods
def compare_methods(row):

    ks_flag = row["KS Drift Detected"]
    psi_flag = row["PSI Score"] >= 0.10

    if ks_flag and psi_flag:
        return "Both methods indicate change"

    elif ks_flag:
        return "KS only indicates change"

    elif psi_flag:
        return "PSI only indicates change"

    else:
        return "No significant change indicated"


report["Combined Assessment"] = report.apply(
    compare_methods,
    axis=1
)


report.to_csv(
    "data/production/unified_drift_report.csv",
    index=False
)

print("\nUNIFIED DRIFT DETECTION REPORT")
print("=" * 100)

print(report.to_string(index=False))

print("\nUnified report saved successfully!")
