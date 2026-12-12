
import pandas as pd
import numpy as np

# Load datasets
reference = pd.read_csv("data/reference/reference_data.csv")
production = pd.read_csv("data/production/production_data.csv")

print("DATA QUALITY REPORT")
print("=" * 60)

# 1. Schema check
missing_columns = set(reference.columns) - set(production.columns)
extra_columns = set(production.columns) - set(reference.columns)

# 2. Missing values
reference_missing = reference.isnull().sum().sum()
production_missing = production.isnull().sum().sum()

# 3. Duplicate records
reference_duplicates = reference.duplicated().sum()
production_duplicates = production.duplicated().sum()

# 4. Infinite values
reference_infinite = np.isinf(
    reference.select_dtypes(include=np.number)
).sum().sum()

production_infinite = np.isinf(
    production.select_dtypes(include=np.number)
).sum().sum()

print("Reference rows:", len(reference))
print("Production rows:", len(production))

print("\nSchema check")
print("Missing columns:", missing_columns)
print("Extra columns:", extra_columns)

print("\nMissing values")
print("Reference:", reference_missing)
print("Production:", production_missing)

print("\nDuplicate rows")
print("Reference:", reference_duplicates)
print("Production:", production_duplicates)

print("\nInfinite values")
print("Reference:", reference_infinite)
print("Production:", production_infinite)

print("\nData quality checks completed!")
