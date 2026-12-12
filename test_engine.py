import pandas as pd

from src.monitoring_engine import (
    check_data_quality,
    run_drift_detection
)

reference = pd.read_csv(
    "data/reference/reference_data.csv"
)

production = pd.read_csv(
    "data/production/production_data.csv"
)

print("DATA QUALITY")
print(check_data_quality(reference, production))

print("\nDRIFT REPORT")

features = list(reference.columns)

report = run_drift_detection(
    reference,
    production,
    features
)

print(report.to_string(index=False))