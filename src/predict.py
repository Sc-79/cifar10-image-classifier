
from pathlib import Path
import numpy as np
from PIL import Image
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_cifar10_model.keras"

CLASS_NAMES = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

def predict_image(image_path):
    model = keras.models.load_model(MODEL_PATH)

    image = Image.open(image_path).convert("RGB")
    image = image.resize((32, 32))

    image_array = np.array(image, dtype=np.float32)
    image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)

    predicted_index = int(np.argmax(probabilities[0]))
    confidence = float(probabilities[0][predicted_index])

    print("\n========== PREDICTION RESULT ==========")
    print("Predicted Class:", CLASS_NAMES[predicted_index])
    print(f"Confidence: {confidence * 100:.2f}%")

    print("\nAll Class Probabilities:")
    for index, class_name in enumerate(CLASS_NAMES):
        print(
            f"{class_name}: "
            f"{probabilities[0][index] * 100:.2f}%"
        )


if __name__ == "__main__":
    image_path = input("Enter image path: ").strip().strip('"')

    if not Path(image_path).is_file():
        raise FileNotFoundError("Image file not found.")

    predict_image(image_path)
