
import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE = Path("data/prepared")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(exist_ok=True)

# Load configuration
with open(BASE / "model_config.json") as f:
    config = json.load(f)

FEATURES = config["input_features"]
NUMERIC = config["numeric_features"]
CATEGORICAL = config["categorical_features"]

train = pd.read_csv(BASE / "train.csv")
test = pd.read_csv(BASE / "test.csv")

print("DATASETS LOADED")
print("Training records:", len(train))
print("Testing records:", len(test))

# Prepare feature preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, NUMERIC),
    ("categorical", categorical_pipeline, CATEGORICAL)
])

# Define three prediction tasks
TASKS = {
    "fault_classification": (
        "fault_type",
        "classification"
    ),
    "health_classification": (
        "health_status",
        "classification"
    ),
    "rul_regression": (
        "rul_seconds",
        "regression"
    )
}

results = {}

for task_name, (target, task_type) in TASKS.items():

    print("\n" + "=" * 50)
    print("TRAINING:", task_name)
    print("TARGET:", target)
    print("=" * 50)

    X_train = train[FEATURES]
    X_test = test[FEATURES]

    y_train = train[target]
    y_test = test[target]

    if task_type == "classification":

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )

    else:

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    predictions = pipeline.predict(X_test)

    if task_type == "classification":

        accuracy = accuracy_score(
            y_test, predictions
        )

        print("\nACCURACY:", accuracy)

        print("\nCLASSIFICATION REPORT:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

        print("\nCONFUSION MATRIX:")
        print(confusion_matrix(
            y_test,
            predictions
        ))

        results[task_name] = {
            "accuracy": float(accuracy)
        }

    else:

        mae = mean_absolute_error(
            y_test, predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        print("\nMAE:", mae)
        print("RMSE:", rmse)
        print("R2 SCORE:", r2)

        results[task_name] = {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2)
        }

    # Save complete preprocessing + model pipeline
    model_path = MODEL_DIR / f"{task_name}.joblib"

    joblib.dump(pipeline, model_path)

    print("\nMODEL SAVED:", model_path)

# Save evaluation results
with open(MODEL_DIR / "evaluation_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 50)
print("ALL THREE MODELS TRAINED")
print("=" * 50)
print("Saved inside:", MODEL_DIR)
