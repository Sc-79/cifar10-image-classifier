
from pathlib import Path
import shutil
import kagglehub

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Destination folder
DATA_DIR = BASE_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading CIFAR-10 dataset...")

# Download dataset
download_path = kagglehub.dataset_download(
    "fedesoriano/cifar10-python-in-csv"
)

print("Downloaded location:", download_path)

# Find CSV files
download_dir = Path(download_path)
csv_files = list(download_dir.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        "No CSV files found in downloaded dataset."
    )

# Copy all CSV files
for source_file in csv_files:

    destination_file = DATA_DIR / source_file.name

    shutil.copy2(
        source_file,
        destination_file
    )

    print("Copied:", destination_file.name)

print("\nDataset download and copy completed!")

print("\nProject Dataset Files:")

for file in DATA_DIR.iterdir():
    print(file.name)
