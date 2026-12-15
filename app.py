
from pathlib import Path
import hashlib

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "best_cifar10_model.keras"
)

CLASS_NAMES = [
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck"
]

st.set_page_config(
    page_title="VisionAI - Image Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

.stApp {
    background: #080d1b;
    color: #f1f5f9;
    font-family: Inter, sans-serif;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

h1, h2, h3 {
    color: #f8fafc !important;
    font-family: Inter, sans-serif !important;
}

p, label {
    color: #cbd5e1;
}

.hero-label {
    color: #22d3ee;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero-title {
    font-size: clamp(36px, 5vw, 58px);
    font-weight: 800;
    line-height: 1.15;
    color: white;
    margin-top: 15px;
}

.hero-description {
    color: #94a3b8;
    font-size: 16px;
    margin-top: 12px;
}

div[data-testid="stFileUploader"] {
    background: #111a2e;
    border: 1px dashed #64748b;
    border-radius: 16px;
    padding: 14px;
}

div[data-testid="stImage"] img {
    border-radius: 16px;
    border: 1px solid #334155;
}

div[data-testid="stMetric"] {
    background: #111d32;
    border: 1px solid #293851;
    border-radius: 15px;
    padding: 18px;
}

div[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

div[data-testid="stMetricValue"] {
    color: #67e8f9;
}

.stButton > button {
    background: linear-gradient(100deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 48px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    border: 1px solid #22d3ee;
    color: white;
}

div[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #6366f1, #22d3ee);
}

hr {
    border-color: #26344d;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return keras.models.load_model(MODEL_PATH)


# =========================================================
# 4. IMAGE PREPROCESSING AND PREDICTION
# =========================================================

def predict_image(model, uploaded_image):

    image = uploaded_image.convert("RGB")

    resized_image = image.resize((32, 32))

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(predictions)
    )

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(
        predictions[predicted_index]
    )

    return predicted_class, confidence, predictions


# =========================================================
# 5. SESSION STATE
# =========================================================

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "image_hash" not in st.session_state:
    st.session_state.image_hash = None

if "history" not in st.session_state:
    st.session_state.history = []


# =========================================================
# 6. HEADER
# =========================================================

st.markdown(
    '<div class="hero-label">✦ VISIONAI / COMPUTER VISION</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-title">See beyond the image.</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-description">'
    'Upload an image and discover what your deep learning '
    'model predicts.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =========================================================
# 7. MAIN INTERFACE
# =========================================================

left_column, right_column = st.columns(
    [1, 1.15],
    gap="large"
)


# =========================================================
# 8. IMAGE UPLOAD
# =========================================================

with left_column:

    with st.container(border=True):

        st.subheader("📤 Image Workspace")

        st.caption(
            "Upload a JPG, JPEG or PNG image for classification."
        )

        uploaded_file = st.file_uploader(
            "Choose your image",
            type=["jpg", "jpeg", "png"],
            key="image_upload"
        )

        if uploaded_file is not None:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            current_hash = hashlib.sha256(
                uploaded_file.getvalue()
            ).hexdigest()

            if current_hash != st.session_state.image_hash:

                st.session_state.image_hash = current_hash
                st.session_state.prediction = None

            st.image(
                image,
                width="stretch",
                caption="Uploaded Image"
            )

            st.caption(
                f"Resolution: {image.width} × {image.height}"
            )

            classify_button = st.button(
                "✦ Analyze Image",
               width="stretch"
            )

        else:

            image = None
            classify_button = False

            st.info(
                "🖼️ Your image goes here. "
                "Upload an image to start."
            )


# =========================================================
# 9. EXECUTE PREDICTION
# =========================================================

if classify_button and image is not None:

    try:

        with st.spinner("AI is analyzing your image..."):

            model = load_model()

            label, confidence, probabilities = predict_image(
                model,
                image
            )

            st.session_state.prediction = {
                "label": label,
                "confidence": confidence,
                "probabilities": probabilities.tolist()
            }

            st.session_state.history.insert(
                0,
                {
                    "label": label,
                    "confidence": confidence
                }
            )

            st.session_state.history = (
                st.session_state.history[:10]
            )

    except Exception as error:

        st.error(f"Prediction error: {error}")


# =========================================================
# 10. PREDICTION RESULTS
# =========================================================

with right_column:

    with st.container(border=True):

        st.subheader("✨ Intelligence Results")

        st.caption(
            "CNN prediction and class probability analysis."
        )

        result = st.session_state.prediction

        if result is None:

            st.info(
                "🧠 Waiting for an image. "
                "Upload an image and click Analyze Image."
            )

        else:

            label = result["label"]

            confidence = result["confidence"]

            probabilities = np.array(
                result["probabilities"]
            )

            st.caption("TOP PREDICTION")

            st.title(f"🎯 {label}")

            st.metric(
                "Model Score",
                f"{confidence * 100:.2f}%"
            )

            # Confidence warning
            if confidence < 0.50:

                st.error(
                    "Low confidence: The model is uncertain "
                    "about this prediction."
                )

            elif confidence < 0.75:

                st.warning(
                    "Moderate confidence: Treat this prediction "
                    "with caution."
                )

            else:

                st.info(
                    "High model score. This does not guarantee "
                    "that the prediction is correct."
                )

            st.divider()

            # Top 3 predictions
            st.subheader("🏆 Top 3 Predictions")

            top_indices = np.argsort(
                probabilities
            )[::-1][:3]

            metric_columns = st.columns(3)

            for column, index in zip(
                metric_columns,
                top_indices
            ):

                with column:

                    st.metric(
                        CLASS_NAMES[index],
                        f"{probabilities[index] * 100:.2f}%"
                    )

            st.divider()

            # All class probabilities
            st.subheader("📊 Class Probability Analysis")

            sorted_indices = np.argsort(
                probabilities
            )[::-1]

            for index in sorted_indices:

                class_name = CLASS_NAMES[index]

                percentage = float(
                    probabilities[index] * 100
                )

                st.write(
                    f"**{class_name}**"
                )

                st.progress(
                    percentage / 100.0,
                    text=f"{percentage:.2f}%"
                )

            st.caption(
                "These are relative softmax scores, not calibrated "
                "probabilities. The model always chooses among "
                "the 10 CIFAR-10 categories, even for unsupported images."
            )


# =========================================================
# 11. SUPPORTED IMAGE CATEGORIES
# =========================================================

st.divider()

st.subheader("🎓 Supported CIFAR-10 Categories")

st.caption(
    "This model was trained to classify only these 10 categories."
)

category_columns = st.columns(5)

for index, category in enumerate(CLASS_NAMES):

    with category_columns[index % 5]:

        st.info(category)


# =========================================================
# 12. PREDICTION HISTORY
# =========================================================

if st.session_state.history:

    st.divider()

    st.subheader("🕘 Recent Prediction History")

    for number, item in enumerate(
        st.session_state.history,
        start=1
    ):

        st.write(
            f"{number}. **{item['label']}** — "
            f"{item['confidence'] * 100:.2f}%"
        )

    if st.button("Clear History"):

        st.session_state.history = []

        st.rerun()


# =========================================================
# 13. FOOTER
# =========================================================

st.divider()

st.markdown(
    '<div class="footer">'
    'VISIONAI · POWERED BY CONVOLUTIONAL NEURAL NETWORKS'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="footer">'
    'CIFAR-10 Image Classification · Deep Learning Project'
    '</div>',
    unsafe_allow_html=True
)
