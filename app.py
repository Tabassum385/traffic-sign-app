import os
import tempfile

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from features import extract_handcrafted_features

CLASS_NAMES = [
    "Speed limit 30", "Priority road", "Yield", "Stop", "No entry",
    "Road work", "Traffic signals", "Children crossing",
    "Turn right ahead", "Turn left ahead",
]


@st.cache_resource
def load_models():
    lr_model = joblib.load("models/traffic_sign_handcrafted_logistic_regression.joblib")
    cnn_model = tf.keras.models.load_model("models/traffic_sign_simple_cnn.keras")
    return lr_model, cnn_model


def predict_logistic(pil_image, lr_model):
    # Your feature function reads from a file path, so save the upload temporarily
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        pil_image.save(f.name)
        path = f.name
    try:
        features = np.asarray(extract_handcrafted_features(path)).reshape(1, -1)
    finally:
        os.remove(path)
    return lr_model.predict_proba(features)[0]


def predict_cnn(pil_image, cnn_model):
    # Same resize as decode_and_resize_image() in the notebook (raw 0-255 floats)
    rgb = np.array(pil_image.convert("RGB"))
    resized = tf.image.resize(rgb, (128, 128)).numpy().astype("float32")
    return cnn_model.predict(resized[None, ...], verbose=0)[0]


st.set_page_config(page_title="Traffic Sign Classifier", page_icon="🚦")
st.title("🚦 Traffic Sign Classifier")
st.write("Upload a photo of a German traffic sign. Two models will classify it.")

lr_model, cnn_model = load_models()

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "ppm", "bmp"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Your image", width=250)

    with st.spinner("Classifying..."):
        lr_probs = predict_logistic(image, lr_model)
        cnn_probs = predict_cnn(image, cnn_model)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Handcrafted + Logistic Regression")
        i = int(np.argmax(lr_probs))
        st.metric("Prediction", CLASS_NAMES[i], f"{lr_probs[i]:.1%} confidence")
    with col2:
        st.subheader("Simple CNN")
        i = int(np.argmax(cnn_probs))
        st.metric("Prediction", CLASS_NAMES[i], f"{cnn_probs[i]:.1%} confidence")

    with st.expander("All class probabilities"):
        st.bar_chart({
            "Logistic Regression": lr_probs,
            "CNN": cnn_probs,
        }, x=None)
        st.caption("Class order: " + ", ".join(CLASS_NAMES))
