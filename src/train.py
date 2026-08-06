import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# File Paths
# -----------------------------
TRAIN_DATA = "data/prepared/train.csv"

MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")

# -----------------------------
# Load Dataset
# -----------------------------
print("=" * 50)
print("Loading Training Dataset...")
print("=" * 50)

df = pd.read_csv(TRAIN_DATA)

print("Dataset Loaded Successfully!")

# -----------------------------
# Features & Target
# -----------------------------
X_train = df.drop(columns=["Class"])
y_train = df["Class"]

print("\nTraining Samples :", X_train.shape[0])
print("Features :", X_train.shape[1])

# -----------------------------
# Create Model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

print("\nTraining Model...")

model.fit(X_train, y_train)

print("Training Completed!")

# -----------------------------
# Save Model
# -----------------------------
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("\nModel Saved Successfully!")

print(MODEL_PATH)