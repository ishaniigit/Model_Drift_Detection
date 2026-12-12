
import pandas as pd

# Load reference features and their corresponding labels
reference = pd.read_csv(
    "data/reference/reference_data.csv"
)

reference_labels = pd.read_csv(
    "data/reference/reference_labels.csv"
)

# Repeat the exact sampling procedure used in data_simulator.py
sampled = reference.sample(
    n=3000,
    replace=True,
    random_state=42
)

# Retrieve labels using the sampled row indices
production_labels = reference_labels.iloc[
    sampled.index
].reset_index(drop=True)

# Save production labels
production_labels.to_csv(
    "data/production/production_labels.csv",
    index=False
)

print("Production labels generated successfully!")
print("Production labels shape:", production_labels.shape)
print(production_labels.head())
