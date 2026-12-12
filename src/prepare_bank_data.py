
import os
import pandas as pd

data = pd.read_csv(
    "data/raw/bank-additional-full.csv",
    sep=";"
)

print("Original dataset shape:", data.shape)

X = data.drop(columns=["y"])
y = data["y"]


split_index = int(len(data) * 0.70)

reference_data = X.iloc[:split_index].copy()
production_data = X.iloc[split_index:].copy()

reference_labels = y.iloc[:split_index].copy()
production_labels = y.iloc[split_index:].copy()


output_dir = "data/bank_marketing"

os.makedirs(output_dir, exist_ok=True)

reference_data.to_csv(
    f"{output_dir}/reference_data.csv",
    index=False
)

production_data.to_csv(
    f"{output_dir}/production_data.csv",
    index=False
)

reference_labels.to_csv(
    f"{output_dir}/reference_labels.csv",
    index=False
)

production_labels.to_csv(
    f"{output_dir}/production_labels.csv",
    index=False
)


print("\nSPLIT COMPLETED")

print("Reference dataset:", reference_data.shape)
print("Production dataset:", production_data.shape)

print("\nReference target distribution:")
print(reference_labels.value_counts(normalize=True))

print("\nProduction target distribution:")
print(production_labels.value_counts(normalize=True))

print("\nNumerical features:")
print(
    reference_data.select_dtypes(include="number").columns.tolist()
)

print("\nCategorical features:")
print(
    reference_data.select_dtypes(exclude="number").columns.tolist()
)

print("\nAll files saved in:", output_dir)
