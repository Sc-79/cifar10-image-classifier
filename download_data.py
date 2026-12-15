
from pathlib import Path
import kagglehub

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Download dataset from Kaggle
print("Downloading CIFAR-10 dataset...")

path = kagglehub.dataset_download(
    "fedesoriano/cifar10-python-in-csv"
)

print("Dataset downloaded successfully!")
print("Original download path:", path)

# Create destination folder
DATA_DIR = BASE_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Dataset destination:", DATA_DIR)
