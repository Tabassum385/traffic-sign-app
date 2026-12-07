import time

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow import keras

import config
import features


def load_image(source):
    """Accepts a file path or Streamlit UploadedFile; returns an RGB uint8 array."""
    return np.array(Image.open(source).convert("RGB"), dtype=np.uint8)


@st.cache_resource(show_spinner="Loading the machine learning model...")
def get_ml_params():
    data = np.load(config.ML_PARAMS_PATH)
    return {key: data[key] for key in data.files}


@st.cache_resource(show_spinner="Loading the CNN model...")
def get_cnn_model():
    return keras.models.load_model(config.CNN_MODEL_PATH, compile=False)


def predict_ml(image_rgb):
    """Same maths as StandardScaler + multinomial Logistic Regression.
    Returns (class probabilities, seconds taken incl. feature extraction)."""
    p = get_ml_params()
    start = time.perf_counter()
    vector = features.extract_handcrafted_features(image_rgb).astype(np.float64)
    scaled = (vector - p["mean"]) / p["scale"]
    logits = p["coef"] @ scaled + p["intercept"]
    logits = logits - logits.max()
    probs = np.exp(logits)
    probs = probs / probs.sum()
    return probs, time.perf_counter() - start


def _cnn_input(image_rgb):
    # Same bilinear resize as the notebook's decode_and_resize_image
    tensor = tf.image.resize(image_rgb.astype("float32"), config.CNN_IMAGE_SIZE)
    return np.expand_dims(tensor.numpy(), axis=0)


def predict_cnn(image_rgb):
    """Returns (class probabilities, seconds taken)."""
    model = get_cnn_model()
    batch = _cnn_input(image_rgb)
    start = time.perf_counter()
    probs = model.predict(batch, verbose=0)[0]
    return probs, time.perf_counter() - start


def cnn_feature_maps(image_rgb):
    """Activations of the first convolution layer, shape (H, W, filters)."""
    model = get_cnn_model()
    first_conv = next(layer for layer in model.layers if isinstance(layer, keras.layers.Conv2D))
    activation_model = keras.Model(inputs=model.inputs, outputs=first_conv.output)
    return activation_model.predict(_cnn_input(image_rgb), verbose=0)[0]
