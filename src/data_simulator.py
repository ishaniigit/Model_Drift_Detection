
import pandas as pd
import numpy as np

# Load reference dataset
reference = pd.read_csv("data/reference/reference_data.csv")

# Reproducibility
np.random.seed(42)

# Create production data with the same distribution
production = reference.sample(
    n=3000,
    replace=True,
    random_state=42
).copy()

# Introduce artificial drift
production["MedInc"] = production["MedInc"] * 1.4

production["HouseAge"] = np.clip(
    production["HouseAge"] + 8,
    1,
    52
)

production["AveRooms"] = production["AveRooms"] * 1.3

# Save production data
production.to_csv(
    "data/production/production_data.csv",
    index=False
)

print("Production data generated successfully!")

print("\nReference statistics:")
print(reference[["MedInc", "HouseAge", "AveRooms"]].mean())

print("\nProduction statistics:")
print(production[["MedInc", "HouseAge", "AveRooms"]].mean())
