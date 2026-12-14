import pandas as pd
import json
from pathlib import Path

BASE = Path("data/prepared")

TRAIN_FILE = BASE / "train.csv"
TEST_FILE = BASE / "test.csv"

# Load datasets
train = pd.read_csv(TRAIN_FILE)
test = pd.read_csv(TEST_FILE)

print("DATASETS LOADED")
print("Training records:", len(train))
print("Testing records:", len(test))

# Columns excluded from model inputs
EXCLUDED = [
    "run_id",
    "sample_index",
    "uptime_ms",
    "fault_type",
    "health_status",
    "rul_seconds",
    "degradation_index"
]

# Model input features
FEATURES = [
    "throttle_us",
    "rpm",
    "pulses_1s",
    "vibration_active",
    "vibration_events_1s",
    "vibration_events_total",
    "motor_temp_C",
    "ambient_temp_C",
    "humidity_pct",
    "audio_rms",
    "audio_peak",
    "mic_ready",
    "operating_condition",
    "temperature_difference",
    "audio_to_vibration",
    "vibration_rate",
    "rpm_per_throttle",
    "rpm_rolling_mean",
    "rpm_rolling_std",
    "motor_temp_C_rolling_mean",
    "motor_temp_C_rolling_std",
    "vibration_events_1s_rolling_mean",
    "vibration_events_1s_rolling_std",
    "audio_rms_rolling_mean",
    "audio_rms_rolling_std"
]

# Verify required columns
for name, df in [("TRAIN", train), ("TEST", test)]:
    missing = set(FEATURES) - set(df.columns)

    if missing:
        raise ValueError(f"{name} missing features: {missing}")

# Prevent target leakage
if set(FEATURES) & set(EXCLUDED):
    raise ValueError("Target leakage detected!")

# Prediction tasks
TASKS = {
    "fault_classification": "fault_type",
    "health_classification": "health_status",
    "rul_regression": "rul_seconds"
}

# Validate and inspect targets
for task, target in TASKS.items():

    print("\n================================")
    print("TASK:", task)
    print("TARGET:", target)
    print("================================")

    for name, df in [("TRAIN", train), ("TEST", test)]:

        if df[target].isnull().any():
            raise ValueError(
                f"Missing target values in {name}: {target}"
            )

        series = df[target]

        print(f"\n{name} target information:")

        if pd.api.types.is_numeric_dtype(series):

            print("Type: Numerical")
            print("Minimum:", series.min())
            print("Maximum:", series.max())
            print("Mean:", series.mean())

        else:

            print("Type: Categorical")
            print("Classes:", series.value_counts().to_dict())

    print("Target verification: PASSED")

# Identify numeric and categorical input features
numeric = [
    col for col in FEATURES
    if pd.api.types.is_numeric_dtype(train[col])
]

categorical = [
    col for col in FEATURES
    if col not in numeric
]

# Check feature types in testing dataset
for col in numeric:
    if not pd.api.types.is_numeric_dtype(test[col]):
        raise ValueError(f"Feature datatype mismatch: {col}")

# Build configuration
config = {
    "input_features": FEATURES,
    "numeric_features": numeric,
    "categorical_features": categorical,
    "excluded_features": EXCLUDED,
    "tasks": TASKS,
    "training_file": str(TRAIN_FILE),
    "testing_file": str(TEST_FILE),
    "training_records": int(len(train)),
    "testing_records": int(len(test)),
    "training_runs": int(train["run_id"].nunique()),
    "testing_runs": int(test["run_id"].nunique()),
    "model_training_completed": False
}

# Save configuration
OUTPUT = BASE / "model_config.json"

with open(OUTPUT, "w") as f:
    json.dump(config, f, indent=4)

print("\n================================")
print("MODEL CONFIGURATION COMPLETED")
print("================================")

print("Total input features:", len(FEATURES))
print("Numeric features:", len(numeric))
print("Categorical features:", len(categorical))
print("Prediction tasks:", len(TASKS))
print("Training records:", len(train))
print("Testing records:", len(test))
print("Training runs:", config["training_runs"])
print("Testing runs:", config["testing_runs"])
print("Model training: NOT STARTED")
print("Saved:", OUTPUT)

print("\nCONFIGURATION VALIDATION SUCCESSFUL")
