import os
import json
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -----------------------------
# File Paths
# -----------------------------
TEST_DATA = "data/prepared/test.csv"

MODEL_PATH = "model/model.pkl"

METRICS_DIR = "metrics"
METRICS_PATH = os.path.join(METRICS_DIR, "metrics.json")

# -----------------------------
# Load Test Dataset
# -----------------------------
print("=" * 50)
print("Loading Test Dataset...")
print("=" * 50)

df = pd.read_csv(TEST_DATA)

X_test = df.drop(columns=["Class"])
y_test = df["Class"]

print("Test Samples :", len(df))

# -----------------------------
# Load Model
# -----------------------------
print("\nLoading Model...")

model = joblib.load(MODEL_PATH)

print("Model Loaded Successfully!")

# -----------------------------
# Prediction
# -----------------------------
print("\nMaking Predictions...")

y_pred = model.predict(X_test)

# -----------------------------
# Metrics
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

# -----------------------------
# Print Results
# -----------------------------
print("\nEvaluation Results")
print("-" * 40)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# -----------------------------
# Save Metrics
# -----------------------------
metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1)
}

os.makedirs(METRICS_DIR, exist_ok=True)

with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=4)

print("\nMetrics Saved Successfully!")

print(METRICS_PATH)