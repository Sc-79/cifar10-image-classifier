
from pathlib import Path
import pandas as pd

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset directory
DATA_DIR = BASE_DIR / "data" / "raw"

# Find CSV files
csv_files = list(DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        "No CSV files found. Download the dataset first."
    )

print("Available Dataset Files:")

for file in csv_files:
    print(file.name)

# Inspect the first CSV file
dataset_path = csv_files[0]

print("\nInspecting:", dataset_path.name)

df = pd.read_csv(dataset_path)

# Dataset information
print("\n========== DATASET INFORMATION ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nTarget Label Distribution:")

if "label" in df.columns:
    print(df["label"].value_counts().sort_index())
else:
    print("Label column not found. Check the column names.")

print("\nDataset Inspection Completed!")
