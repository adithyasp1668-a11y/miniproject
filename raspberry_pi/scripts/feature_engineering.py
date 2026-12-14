
import pandas as pd
import numpy as np
from pathlib import Path

INPUT = Path("data/synthetic/bldc_synthetic_sensor_dataset.csv")
OUTPUT = Path("data/synthetic/bldc_engineered_dataset.csv")

df = pd.read_csv(INPUT)

# Sort records by motor run and sample
df = df.sort_values(
    ["run_id", "sample_index"]
).reset_index(drop=True)

# Sensor-derived features
df["temperature_difference"] = (
    df["motor_temp_C"] - df["ambient_temp_C"]
)

df["audio_to_vibration"] = (
    df["audio_rms"] / (df["vibration_events_1s"] + 1)
)

df["vibration_rate"] = (
    df["vibration_events_1s"]
)

df["rpm_per_throttle"] = (
    df["rpm"] / df["throttle_us"].replace(0, np.nan)
)

# Rolling statistics within each motor run
sensor_columns = [
    "rpm",
    "motor_temp_C",
    "vibration_events_1s",
    "audio_rms"
]

for col in sensor_columns:
    grouped = df.groupby("run_id")[col]

    df[f"{col}_rolling_mean"] = (
        grouped.transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )
    )

    df[f"{col}_rolling_std"] = (
        grouped.transform(
            lambda x: x.rolling(5, min_periods=1).std()
        ).fillna(0)
    )

# Preserve labels for future training
df.to_csv(OUTPUT, index=False)

print("FEATURE ENGINEERING COMPLETED")
print("Original records:", len(pd.read_csv(INPUT)))
print("Engineered records:", len(df))
print("Original features: 20")
print("New total features:", len(df.columns))
print("Output:", OUTPUT)
print("\nNew features:")
print(df.columns.tolist())
