
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Find training CSV
csv_files = list(DATA_DIR.glob("*.csv"))

train_file = next(
    (f for f in csv_files if "train" in f.name.lower()),
    None
)

if train_file is None:
    raise FileNotFoundError("Training CSV not found.")

print("Loading:", train_file.name)

# Load one Cat image
df = pd.read_csv(train_file)

pixel_columns = sorted(
    [c for c in df.columns if c.startswith("pixel")],
    key=lambda x: int(x.replace("pixel", ""))
)

cat_rows = df[df["label"] == 3]

if cat_rows.empty:
    raise ValueError("No Cat image found.")

pixels = cat_rows.iloc[0][pixel_columns].to_numpy(
    dtype=np.uint8
)

if len(pixels) != 3072:
    raise ValueError("Expected 3072 pixel values.")

# Interpretation 1: HWC
image_hwc = pixels.reshape(32, 32, 3)

# Interpretation 2: CHW
image_chw = pixels.reshape(3, 32, 32).transpose(1, 2, 0)

# Display both
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(image_hwc)
axes[0].set_title("Interpretation A: HWC")
axes[0].axis("off")

axes[1].imshow(image_chw)
axes[1].set_title("Interpretation B: CHW")
axes[1].axis("off")

plt.suptitle("CIFAR-10 RGB Format Diagnosis")
plt.tight_layout()

output_path = REPORT_DIR / "rgb_format_diagnosis.png"

plt.savefig(output_path, dpi=150)
plt.show()

print("\nDiagnosis completed.")
print("Saved:", output_path)
print("Pixel columns:", len(pixel_columns))
print("Cat samples:", len(cat_rows))
