
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE = Path("data/prepared")
MODEL_DIR = Path("models")
RESULT_DIR = Path("results")

RESULT_DIR.mkdir(exist_ok=True)

# Load test dataset and configuration
test = pd.read_csv(BASE / "test.csv")

with open(BASE / "model_config.json") as f:
    config = json.load(f)

FEATURES = config["input_features"]

X_test = test[FEATURES]

results = {}

# =====================================
# 1. FAULT CLASSIFICATION
# =====================================

print("\nFAULT CLASSIFICATION EVALUATION")

fault_model = joblib.load(
    MODEL_DIR / "fault_classification.joblib"
)

y_true = test["fault_type"]
y_pred = fault_model.predict(X_test)

fault_accuracy = accuracy_score(y_true, y_pred)

print("Accuracy:", fault_accuracy)
print(classification_report(y_true, y_pred))

results["fault_classification"] = {
    "accuracy": float(fault_accuracy)
}

disp = ConfusionMatrixDisplay(
    confusion_matrix(y_true, y_pred),
    display_labels=fault_model.classes_
)

disp.plot(cmap="Blues", xticks_rotation=45)
plt.title("Fault Classification Confusion Matrix")
plt.tight_layout()
plt.savefig(RESULT_DIR / "fault_confusion_matrix.png")
plt.close()

# =====================================
# 2. HEALTH CLASSIFICATION
# =====================================

print("\nHEALTH CLASSIFICATION EVALUATION")

health_model = joblib.load(
    MODEL_DIR / "health_classification.joblib"
)

y_true = test["health_status"]
y_pred = health_model.predict(X_test)

health_accuracy = accuracy_score(y_true, y_pred)

print("Accuracy:", health_accuracy)
print(classification_report(y_true, y_pred))

results["health_classification"] = {
    "accuracy": float(health_accuracy)
}

disp = ConfusionMatrixDisplay(
    confusion_matrix(y_true, y_pred),
    display_labels=health_model.classes_
)

disp.plot(cmap="Greens", xticks_rotation=45)
plt.title("Health Classification Confusion Matrix")
plt.tight_layout()
plt.savefig(RESULT_DIR / "health_confusion_matrix.png")
plt.close()

# =====================================
# 3. RUL REGRESSION
# =====================================

print("\nRUL REGRESSION EVALUATION")

rul_model = joblib.load(
    MODEL_DIR / "rul_regression.joblib"
)

actual = test["rul_seconds"]
predicted = rul_model.predict(X_test)

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2 = r2_score(actual, predicted)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)

results["rul_regression"] = {
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2)
}

plt.figure(figsize=(9, 6))

plt.scatter(actual, predicted, alpha=0.4)

plt.plot(
    [actual.min(), actual.max()],
    [actual.min(), actual.max()],
    "r--"
)

plt.xlabel("Actual RUL (seconds)")
plt.ylabel("Predicted RUL (seconds)")
plt.title("Actual vs Predicted RUL")
plt.grid(True)
plt.tight_layout()

plt.savefig(RESULT_DIR / "rul_prediction.png")
plt.close()

# =====================================
# 4. FEATURE IMPORTANCE
# =====================================

print("\nFEATURE IMPORTANCE")

for name, model in [
    ("fault", fault_model),
    ("health", health_model),
    ("rul", rul_model)
]:

    preprocessor = model.named_steps["preprocessor"]
    forest = model.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()

    importance = forest.feature_importances_

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance
    }).sort_values(
        "importance",
        ascending=False
    )

    print("\nTop features for", name)
    print(importance_df.head(10).to_string(index=False))

    top = importance_df.head(15).sort_values("importance")

    plt.figure(figsize=(10, 7))

    plt.barh(
        top["feature"],
        top["importance"]
    )

    plt.title(f"{name.title()} Model Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / f"{name}_feature_importance.png"
    )

    plt.close()

# =====================================
# 5. SAVE EVALUATION RESULTS
# =====================================

with open(RESULT_DIR / "evaluation_summary.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n====================================")
print("MODEL EVALUATION COMPLETED")
print("====================================")
print("All graphs saved inside:", RESULT_DIR)
print("Evaluation summary saved.")
