
from pathlib import Path
import numpy as np
from model import build_model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Loading training and testing data...")

X_train = np.load(DATA_DIR / "X_train.npy")
X_test = np.load(DATA_DIR / "X_test.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("Training images:", X_train.shape)
print("Testing images:", X_test.shape)

print("\nBuilding CNN model...")
model = build_model()

# Stop training if validation loss does not improve
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Save the best model
checkpoint = ModelCheckpoint(
    MODEL_DIR / "best_cifar10_model.keras",
    monitor="val_loss",
    save_best_only=True
)

print("\nStarting model training...")

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stopping, checkpoint],
    verbose=1
)

print("\nEvaluating model on test data...")
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\n========== TRAINING RESULTS ==========")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

model.save(MODEL_DIR / "cifar10_model.keras")

print("\nTraining completed!")
print("Model saved in:", MODEL_DIR)
