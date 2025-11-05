# app.py
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os

# ------------------- CONFIG -------------------
MODEL_PATH = "final_model.keras"
IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "Bulging_Eyes",
    "Crossed_Eyes",
    "Glaucoma",
    "Uveitis",
    "Cataract",
    "Retina_Disease"
]

CONFIDENCE_THRESHOLD = 0.60

# ------------------- LOAD MODEL -------------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file `{MODEL_PATH}` not found.")
        st.stop()
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# Show TF version (optional, for debugging)
st.sidebar.caption(f"TensorFlow: {tf.__version__}")

# ------------------- PREPROCESS & PREDICT -------------------
def preprocess(img: Image.Image) -> np.ndarray:
    img = img.resize(IMG_SIZE)
    arr = image.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)

def predict(img: Image.Image):
    x = preprocess(img)
    preds = model.predict(x, verbose=0)[0]
    confidence = float(np.max(preds))
    pred_idx = int(np.argmax(preds))
    return pred_idx, confidence, preds

# ------------------- UI -------------------
st.set_page_config(page_title="Eye Disease Detector", layout="centered")
st.title("Eye Disease Detection")
st.caption("Upload an eye image to detect one of 6 diseases or normal eye.")

uploaded_file = st.file_uploader("Choose image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, use_column_width=True)

    with st.spinner("Predicting..."):
        idx, conf, probs = predict(img)

    if conf >= CONFIDENCE_THRESHOLD:
        st.success(f"**Disease:** {CLASS_NAMES[idx]}")
        st.metric("Confidence", f"{conf:.1%}")
    else:
        st.warning("Low confidence")
        st.info("Eye appears **normal** or image is **invalid** for this model.")

    with st.expander("All probabilities"):
        for name, p in zip(CLASS_NAMES, probs):
            st.write(f"{name}: **{p:.2%}**")
else:
    st.info("Upload an image to start.")

st.markdown("---")
st.caption("Model: MobileNetV2 • Trained with TF 2.19.0 • 76% accuracy")