
import pandas as pd
import numpy as np


reference = pd.read_csv("data/reference/reference_data.csv")


np.random.seed(42)


production = reference.sample(
    n=3000,
    replace=True,
    random_state=42
).copy()


production["MedInc"] = production["MedInc"] * 1.4

production["HouseAge"] = np.clip(
    production["HouseAge"] + 8,
    1,
    52
)

production["AveRooms"] = production["AveRooms"] * 1.3


production.to_csv(
    "data/production/production_data.csv",
    index=False
)

print("Production data generated successfully!")

print("\nReference statistics:")
print(reference[["MedInc", "HouseAge", "AveRooms"]].mean())

print("\nProduction statistics:")
print(production[["MedInc", "HouseAge", "AveRooms"]].mean())
