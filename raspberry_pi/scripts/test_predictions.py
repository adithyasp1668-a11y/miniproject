
import pandas as pd
import joblib
import json

from pathlib import Path

BASE = Path("data/prepared")
MODEL_DIR = Path("models")

# Load test dataset
test = pd.read_csv(BASE / "test.csv")

# Load model configuration
with open(BASE / "model_config.json") as f:
    config = json.load(f)

FEATURES = config["input_features"]

# Load all trained models
fault_model = joblib.load(
    MODEL_DIR / "fault_classification.joblib"
)

health_model = joblib.load(
    MODEL_DIR / "health_classification.joblib"
)

rul_model = joblib.load(
    MODEL_DIR / "rul_regression.joblib"
)

print("=" * 60)
print("BLDC MOTOR PREDICTIVE MAINTENANCE")
print("MODEL PREDICTION TEST")
print("=" * 60)

# Select sample records from test dataset
sample_indices = [0, 100, 500, 1000, 2000]

for index in sample_indices:

    row = test.iloc[[index]]

    X = row[FEATURES]

    # Predictions
    fault_prediction = fault_model.predict(X)[0]

    health_prediction = health_model.predict(X)[0]

    rul_prediction = rul_model.predict(X)[0]

    print("\n" + "-" * 60)
    print("TEST SAMPLE:", index)
    print("-" * 60)

    print("ACTUAL FAULT:", row["fault_type"].iloc[0])
    print("PREDICTED FAULT:", fault_prediction)

    print("ACTUAL HEALTH:", row["health_status"].iloc[0])
    print("PREDICTED HEALTH:", health_prediction)

    print("ACTUAL RUL:",
          row["rul_seconds"].iloc[0], "seconds")

    print("PREDICTED RUL:",
          round(float(rul_prediction), 2), "seconds")

print("\n" + "=" * 60)
print("PREDICTION TEST COMPLETED")
print("=" * 60)

import pandas as pd
import joblib
import json

from pathlib import Path

BASE = Path("data/prepared")
MODEL_DIR = Path("models")

# Load test dataset
test = pd.read_csv(BASE / "test.csv")

# Load model configuration
with open(BASE / "model_config.json") as f:
    config = json.load(f)

FEATURES = config["input_features"]

# Load all trained models
fault_model = joblib.load(
    MODEL_DIR / "fault_classification.joblib"
)

health_model = joblib.load(
    MODEL_DIR / "health_classification.joblib"
)

rul_model = joblib.load(
    MODEL_DIR / "rul_regression.joblib"
)

print("=" * 60)
print("BLDC MOTOR PREDICTIVE MAINTENANCE")
print("MODEL PREDICTION TEST")
print("=" * 60)

# Select sample records from test dataset
sample_indices = [0, 100, 500, 1000, 2000]

for index in sample_indices:

    row = test.iloc[[index]]

    X = row[FEATURES]

    # Predictions
    fault_prediction = fault_model.predict(X)[0]

    health_prediction = health_model.predict(X)[0]

    rul_prediction = rul_model.predict(X)[0]

    print("\n" + "-" * 60)
    print("TEST SAMPLE:", index)
    print("-" * 60)

    print("ACTUAL FAULT:", row["fault_type"].iloc[0])
    print("PREDICTED FAULT:", fault_prediction)

    print("ACTUAL HEALTH:", row["health_status"].iloc[0])
    print("PREDICTED HEALTH:", health_prediction)

    print("ACTUAL RUL:",
          row["rul_seconds"].iloc[0], "seconds")

    print("PREDICTED RUL:",
          round(float(rul_prediction), 2), "seconds")

print("\n" + "=" * 60)
print("PREDICTION TEST COMPLETED")
print("=" * 60)
