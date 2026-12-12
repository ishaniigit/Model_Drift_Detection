
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)



BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "bank_marketing"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "data" / "bank_marketing"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)



X_reference = pd.read_csv(DATA_DIR / "reference_data.csv")
X_production = pd.read_csv(DATA_DIR / "production_data.csv")

y_reference = pd.read_csv(
    DATA_DIR / "reference_labels.csv"
).iloc[:, 0]

y_production = pd.read_csv(
    DATA_DIR / "production_labels.csv"
).iloc[:, 0]

#normalize labels
y_reference = y_reference.astype(str).str.strip().str.lower()
y_production = y_production.astype(str).str.strip().str.lower()

#remove duration because it is only known after the call.
#including it can cause target leakage for precall prediction.
X_reference = X_reference.drop(columns=["duration"], errors="ignore")
X_production = X_production.drop(columns=["duration"], errors="ignore")


X_production = X_production[X_reference.columns]




X_train, X_validation, y_train, y_validation = train_test_split(
    X_reference,
    y_reference,
    test_size=0.20,
    random_state=42,
    stratify=y_reference
)




numeric_features = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=np.number
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])




model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1
    ))
])




print("Training Random Forest classifier...")

model.fit(X_train, y_train)

print("Training completed!")




def evaluate_model(model, X, y, dataset_name):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    positive_index = list(model.classes_).index("yes")

    metrics = {
        "Dataset": dataset_name,
        "Rows": len(X),
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, pos_label="yes", zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, pos_label="yes", zero_division=0
        ),
        "F1 Score": f1_score(
            y, predictions, pos_label="yes", zero_division=0
        ),
        "ROC AUC": roc_auc_score(
            (y == "yes").astype(int),
            probabilities[:, positive_index]
        )
    }

    return metrics




reference_metrics = evaluate_model(
    model,
    X_validation,
    y_validation,
    "Reference Validation"
)

production_metrics = evaluate_model(
    model,
    X_production,
    y_production,
    "Production"
)


#results

results = pd.DataFrame([
    reference_metrics,
    production_metrics
])

print("\nMODEL PERFORMANCE COMPARISON")
print(results.to_string(index=False))

#performance changes
metric_columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC"
]

comparison = {}

for metric in metric_columns:
    comparison[metric + " Change"] = (
        production_metrics[metric]
        - reference_metrics[metric]
    )

print("\nPERFORMANCE CHANGE (Production - Reference)")
for metric, change in comparison.items():
    print(f"{metric}: {change:+.4f}")




results.to_csv(
    OUTPUT_DIR / "performance_results.csv",
    index=False
)

joblib.dump(
    model,
    MODEL_DIR / "bank_marketing_model.joblib"
)

print("\nPerformance results saved successfully!")
print("Trained model saved successfully!")
