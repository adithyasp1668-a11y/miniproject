
import pandas as pd
import numpy as np

FILE = "data/synthetic/bldc_engineered_dataset.csv"

df = pd.read_csv(FILE)

print("\n================================")
print("BLDC DATASET QUALITY REPORT")
print("================================")

# 1. Dataset dimensions
print("\n1. DATASET SIZE")
print("Records:", len(df))
print("Features:", len(df.columns))

# 2. Missing values
print("\n2. MISSING VALUES")
print(df.isnull().sum()[df.isnull().sum() > 0])

# 3. Infinite values
print("\n3. INFINITE VALUES")
numeric = df.select_dtypes(include=np.number)
print(np.isinf(numeric).sum()[np.isinf(numeric).sum() > 0])

# 4. Fault distribution
print("\n4. FAULT DISTRIBUTION")
print(df["fault_type"].value_counts())

# 5. Health distribution
print("\n5. HEALTH STATUS")
print(df["health_status"].value_counts())

# 6. RUL distribution
print("\n6. RUL STATISTICS")
print(df["rul_seconds"].describe())

# 7. Operating conditions
print("\n7. THROTTLE DISTRIBUTION")
print(df["throttle_us"].value_counts().sort_index())

# 8. Run distribution
print("\n8. RUN DISTRIBUTION")
print("Unique runs:", df["run_id"].nunique())
print(df.groupby("fault_type")["run_id"].nunique())

# 9. Sensor ranges
print("\n9. SENSOR RANGES")

sensors = [
    "rpm",
    "motor_temp_C",
    "ambient_temp_C",
    "humidity_pct",
    "vibration_events_1s",
    "audio_rms",
    "audio_peak",
    "degradation_index"
]

for col in sensors:
    if col in df.columns:
        print(
            col,
            "Min:", df[col].min(),
            "Max:", df[col].max()
        )

# 10. Duplicate records
print("\n10. DUPLICATE RECORDS")
print(df.duplicated().sum())

# 11. Label consistency
print("\n11. FAULT / HEALTH COMBINATION")
print(pd.crosstab(df["fault_type"], df["health_status"]))

print("\n================================")
print("QUALITY CHECK COMPLETED")
print("================================")
