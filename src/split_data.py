
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Load processed data
X = np.load(PROCESSED_DIR / "X_images.npy")
y = np.load(PROCESSED_DIR / "y_labels.npy")

print("Original Image Shape:", X.shape)
print("Original Label Shape:", y.shape)

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Save split datasets
np.save(PROCESSED_DIR / "X_train.npy", X_train)
np.save(PROCESSED_DIR / "X_test.npy", X_test)
np.save(PROCESSED_DIR / "y_train.npy", y_train)
np.save(PROCESSED_DIR / "y_test.npy", y_test)

print("\nTrain-Test Split Completed!")
print("Training Images:", X_train.shape)
print("Testing Images:", X_test.shape)
print("Training Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)

print("\nAll split files saved successfully!")
