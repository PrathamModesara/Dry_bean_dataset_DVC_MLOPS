import os
import pandas as pd
from sklearn.model_selection import train_test_split

# -----------------------------
# File Paths
# -----------------------------
RAW_DATA_PATH = "data/raw/Dry_Bean_Dataset.csv"
OUTPUT_FOLDER = "data/prepared"

TRAIN_PATH = os.path.join(OUTPUT_FOLDER, "train.csv")
TEST_PATH = os.path.join(OUTPUT_FOLDER, "test.csv")

# -----------------------------
# Load Dataset
# -----------------------------
print("=" * 50)
print("Loading Dataset...")
print("=" * 50)

df = pd.read_csv(RAW_DATA_PATH)

print("\nDataset Loaded Successfully!\n")

# -----------------------------
# Basic Information
# -----------------------------
print("Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

# -----------------------------
# Missing Values
# -----------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# Remove Duplicate Rows
# -----------------------------
duplicates = df.duplicated().sum()

print(f"\nDuplicate Rows Found: {duplicates}")

if duplicates > 0:
    df = df.drop_duplicates()
    print("Duplicates Removed Successfully!")
else:
    print("No Duplicate Rows Found.")

# -----------------------------
# Create Output Folder
# -----------------------------
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# -----------------------------
# Train-Test Split
# -----------------------------
target_column = "Class"

X = df.drop(columns=[target_column])
y = df[target_column]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

train_df = pd.concat([X_train, y_train], axis=1)
test_df = pd.concat([X_test, y_test], axis=1)

# -----------------------------
# Save Files
# -----------------------------
train_df.to_csv(TRAIN_PATH, index=False)
test_df.to_csv(TEST_PATH, index=False)

print("\nTrain Dataset Saved:")
print(TRAIN_PATH)

print("\nTest Dataset Saved:")
print(TEST_PATH)

print("\nTraining Shape:", train_df.shape)
print("Testing Shape :", test_df.shape)

print("\nData Preparation Completed Successfully!")