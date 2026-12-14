
import pandas as pd

FILE = "data/synthetic/bldc_engineered_dataset.csv"
df = pd.read_csv(FILE)

print("\n========== FAULT DISTRIBUTION ==========")
print(df["fault_type"].value_counts())

print("\n========== RUN DISTRIBUTION ==========")
print("Total motor runs:", df["run_id"].nunique())

print("\nSamples per run:")
print(df.groupby("run_id").size().describe())

print("\n========== FAULTS PER RUN ==========")
faults_per_run = df.groupby("run_id")["fault_type"].nunique()
print(faults_per_run.value_counts())

print("\nRuns containing multiple fault labels:")
print(faults_per_run[faults_per_run > 1])

print("\n========== HEALTH STATUS PER RUN ==========")
print(
    df.groupby(["run_id", "health_status"])
      .size()
      .head(20)
)

print("\n========== RUL CHECK ==========")
print("Minimum RUL:", df["rul_seconds"].min())
print("Maximum RUL:", df["rul_seconds"].max())

print("\n========== RUN INTEGRITY COMPLETE ==========")
