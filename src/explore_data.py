import pandas as pd

# Load reference data
df = pd.read_csv("data/reference/reference_data.csv")

print("Dataset shape:")
print(df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nStatistical summary:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())