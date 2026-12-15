
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Find training CSV
csv_files = list(DATA_DIR.glob("*.csv"))

train_file = next(
    (f for f in csv_files if "train" in f.name.lower()),
    None
)

if train_file is None:
    raise FileNotFoundError(
        "Training CSV not found. Check data/raw folder."
    )

print("Loading:", train_file.name)

df = pd.read_csv(train_file)

pixel_columns = [
    column for column in df.columns
    if column.startswith("pixel")
]

if len(pixel_columns) != 3072:
    raise ValueError(
        f"Expected 3072 pixel columns, found {len(pixel_columns)}"
    )

# Extract features and labels
X = df[pixel_columns].to_numpy(dtype=np.float32)
y = df["label"].to_numpy(dtype=np.int64)

# Normalize pixel values
X = X / 255.0

# IMPORTANT:
# CIFAR-10 channel-first format:
# (N, 3, 32, 32)
# Convert to channel-last:
# (N, 32, 32, 3)

X = X.reshape(-1, 3, 32, 32)
X = X.transpose(0, 2, 3, 1)

# Save processed data
np.save(PROCESSED_DIR / "X_images.npy", X)
np.save(PROCESSED_DIR / "y_labels.npy", y)

print("\nPreprocessing completed!")

print("Images:", X.shape)
print("Labels:", y.shape)

print("Pixel minimum:", X.min())
print("Pixel maximum:", X.max())

print("\nLabel distribution:")
print(pd.Series(y).value_counts().sort_index())

print("\nProcessed data saved successfully!")
