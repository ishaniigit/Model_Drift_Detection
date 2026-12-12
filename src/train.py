
import pandas as pd
import numpy as np
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
housing = fetch_california_housing(as_frame=True)

X = housing.data
y = housing.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    min_samples_leaf=2,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("Baseline Model Performance")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)

# Save model
joblib.dump(model, "models/baseline_model.joblib")

# Save reference data
#X_train.to_csv("data/reference/reference_data.csv", index=False)

X_test.to_csv("data/reference/reference_data.csv", index=False)

# Save reference labels
#y_train.to_csv("data/reference/reference_labels.csv", index=False)

y_test.to_csv("data/reference/reference_labels.csv", index=False)


print("Model and reference data saved successfully!")
