
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

INPUT = Path("data/synthetic/bldc_engineered_dataset.csv")
OUTPUT = Path("data/prepared")

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

print("TOTAL RECORDS:", len(df))
print("TOTAL RUNS:", df["run_id"].nunique())

# Check that each run has only one fault type
fault_counts = df.groupby("run_id")["fault_type"].nunique()

if (fault_counts > 1).any():
    raise ValueError("Some runs have inconsistent fault_type labels")

# Split complete motor runs, not individual records
splitter = GroupShuffleSplit(
    n_splits=100,
    test_size=0.20,
    random_state=42
)

selected = None

for train_idx, test_idx in splitter.split(
    df,
    groups=df["run_id"]
):
    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    # Ensure all fault categories exist in both datasets
    if (
        set(df["fault_type"].unique()) <= set(train["fault_type"])
        and
        set(df["fault_type"].unique()) <= set(test["fault_type"])
    ):
        selected = (train, test)
        break

if selected is None:
    raise ValueError("Could not find a suitable grouped split")

train, test = selected

# Check for run leakage
overlap = set(train["run_id"]) & set(test["run_id"])

assert len(overlap) == 0, "DATA LEAKAGE DETECTED!"

# Save datasets
train.to_csv(OUTPUT / "train.csv", index=False)
test.to_csv(OUTPUT / "test.csv", index=False)

# Save summary
with open(OUTPUT / "split_summary.txt", "w") as f:
    f.write("DATASET SPLIT SUMMARY\n")
    f.write("=====================\n")
    f.write(f"Total records: {len(df)}\n")
    f.write(f"Training records: {len(train)}\n")
    f.write(f"Testing records: {len(test)}\n")
    f.write(f"Training runs: {train['run_id'].nunique()}\n")
    f.write(f"Testing runs: {test['run_id'].nunique()}\n")
    f.write(f"Overlapping runs: {len(overlap)}\n")

print("\nDATASET PREPARATION COMPLETED")
print("Training records:", len(train))
print("Testing records:", len(test))
print("Training runs:", train["run_id"].nunique())
print("Testing runs:", test["run_id"].nunique())
print("Overlapping runs:", len(overlap))

print("\nTRAIN FAULT DISTRIBUTION")
print(train["fault_type"].value_counts())

print("\nTEST FAULT DISTRIBUTION")
print(test["fault_type"].value_counts())

print("\nTRAIN HEALTH DISTRIBUTION")
print(train["health_status"].value_counts())

print("\nTEST HEALTH DISTRIBUTION")
print(test["health_status"].value_counts())

print("\nSaved inside:", OUTPUT)
