
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

# CIFAR-10 class names
CLASS_NAMES = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

# Find CSV files containing a label column
csv_files = list(DATA_DIR.glob("*.csv"))

dataset_path = None

for file in csv_files:
    header = pd.read_csv(file, nrows=0)

    if "label" in header.columns:
        dataset_path = file
        break

if dataset_path is None:
    raise FileNotFoundError("CSV file with 'label' column not found.")

print("Loading:", dataset_path.name)

# Load only 100 rows to save memory
df = pd.read_csv(dataset_path, nrows=100)

# Identify pixel columns
pixel_columns = [
    column for column in df.columns
    if column.startswith("pixel")
]

if len(pixel_columns) != 3072:
    raise ValueError(
        f"Expected 3072 pixel columns, found {len(pixel_columns)}. "
        "Check the dataset format before reshaping."
    )

# Show 10 images
fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for index, ax in enumerate(axes.flat):

    pixels = df.loc[index, pixel_columns].to_numpy(dtype=np.uint8)

    # CIFAR-10 stores RGB channels in separate blocks
    image = pixels.reshape(3, 32, 32).transpose(1, 2, 0)

    label = int(df.loc[index, "label"])

    ax.imshow(image)
    ax.set_title(CLASS_NAMES[label])
    ax.axis("off")

plt.tight_layout()

# Save visualization
output_path = BASE_DIR / "reports"
output_path.mkdir(parents=True, exist_ok=True)

plt.savefig(output_path / "sample_images.png", dpi=150)

plt.show()

print("10 sample images displayed successfully!")
print("Saved:", output_path / "sample_images.png")
