"""Page views for the Traffic Sign Recognition web app."""
import base64
import hashlib
import io
import json
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import config
import features
import inference

ALLOWED_TYPES = ["png", "jpg", "jpeg", "ppm", "bmp"]


# ----------------------------------------------------------------- helpers
def show_image(img, caption=None, width=150):
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    elif not isinstance(img, Image.Image):
        img = Image.open(img)
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    caption_html = (f"<div style='text-align:center;font-size:0.85rem;opacity:0.8'>"
                    f"{caption}</div>") if caption else ""
    st.markdown(
        f"<div><img src='data:image/png;base64,{encoded}' width='{width}' "
        f"style='max-width:100%'>{caption_html}</div>",
        unsafe_allow_html=True,
    )


def load_metrics():
    if config.METRICS_PATH.exists():
        return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    return None


def gallery_files(label):
    folder = config.SAMPLES_DIR / str(label)
    return sorted(folder.glob("*.png")) if folder.exists() else []


def gallery_samples():
    items = []
    for c in config.CLASSES:
        items += [(c["label"], path) for path in gallery_files(c["label"])]
    return items


def class_name(label):
    return config.CLASS_NAMES[int(label)]


def image_key(image):
    return hashlib.md5(image.tobytes()).hexdigest()


def to_uint8(array):
    array = np.asarray(array, dtype="float32")
    low, high = float(array.min()), float(array.max())
    if high - low < 1e-9:
        return np.zeros(array.shape, dtype="uint8")
    return ((array - low) / (high - low) * 255).astype("uint8")


def summarize(probs, seconds):
    probs = np.asarray(probs)
    idx = int(np.argmax(probs))
    top = np.argsort(probs)[::-1][:3]
    return {
        "label": idx,
        "name": class_name(idx),
        "confidence": float(probs[idx]),
        "top3": [{"name": class_name(i), "prob": float(probs[i])} for i in top],
        "time_ms": seconds * 1000,
    }


def compute_result(image, image_name, true_label):
    ml_probs, ml_time = inference.predict_ml(image)
    cnn_probs, cnn_time = inference.predict_cnn(image)
    return {
        "image_key": image_key(image),
        "image_name": image_name,
        "true_label": None if true_label is None else int(true_label),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ml": summarize(ml_probs, ml_time),
        "cnn": summarize(cnn_probs, cnn_time),
        "feature_maps": inference.cnn_feature_maps(image),
    }


def history_row(result):
    truth = class_name(result["true_label"]) if result["true_label"] is not None else "—"
    return {
        "Time": result["timestamp"],
        "Image": result["image_name"],
        "True class": truth,
        "ML prediction": result["ml"]["name"],
        "ML confidence (%)": round(result["ml"]["confidence"] * 100, 2),
        "ML time (ms)": round(result["ml"]["time_ms"], 2),
        "CNN prediction": result["cnn"]["name"],
        "CNN confidence (%)": round(result["cnn"]["confidence"] * 100, 2),
        "CNN time (ms)": round(result["cnn"]["time_ms"], 2),
    }


def reset_state():
    st.session_state.result = None
    st.session_state.history = []
    st.session_state.reset_count += 1


def model_table(metrics):
    return pd.DataFrame([
        {
            "Model": m["name"],
            "Accuracy": round(m["accuracy"], 4),
            "Macro F1": round(m["macro_f1"], 4),
            "Avg time (ms)": round(m["avg_time_ms"], 2),
        }
        for m in metrics["models"].values()
    ])


def plot_confusion_matrix(matrix, labels):
    n = len(labels)
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(matrix, cmap="viridis")
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    threshold = matrix.max() / 2
    for i in range(n):
        for j in range(n):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if matrix[i, j] < threshold else "black")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    return fig


def prediction_card(title, summary, true_label):
    st.markdown(f"**{title}**")
    st.metric("Predicted class", summary["name"])
    st.metric("Prediction confidence", f"{summary['confidence'] * 100:.1f}%")
    st.metric("Prediction time", f"{summary['time_ms']:.1f} ms")
    top = pd.DataFrame(summary["top3"]).set_index("name")["prob"]
    st.caption("Top-3 class probabilities")
    st.bar_chart(top)
    if true_label is not None:
        if summary["label"] == true_label:
            st.success("Correct: matches the true class.")
        else:
            st.error(f"Incorrect: true class is {class_name(true_label)}.")


# ----------------------------------------------------------------- pages
def home_page():
    metrics = load_metrics()
    st.title("🚦 Traffic Sign Recognition")
    st.markdown(
        "This web app classifies German traffic signs using two approaches: "
        "**handcrafted features with machine learning** and **automated feature "
        "learning with a convolutional neural network (CNN)**. You can upload a "
        "sign or pick one from the gallery and see how both models respond."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Traffic sign classes", len(config.CLASSES))
    if metrics:
        c2.metric("Test images", metrics.get("test_samples", "—"))
        best = max(metrics["models"].values(), key=lambda m: m["accuracy"])
        c3.metric("Best test accuracy", f"{best['accuracy'] * 100:.2f}%")
    else:
        c2.metric("Test images", "—")
        c3.metric("Best test accuracy", "—")

    st.subheader("Project introduction")
    st.markdown(
        "The project uses a 10-class subset of the **German Traffic Sign Recognition "
        "Benchmark (GTSRB)**. Both approaches are trained on the same images and tested "
        "on the same held-out test set, so their results can be compared directly."
    )

    st.subheader("Project objectives")
    st.markdown(
        "- Build a traffic sign classifier using manually designed computer graphics features.\n"
        "- Build a CNN that learns features directly from pixels.\n"
        "- Compare accuracy, F1-score and prediction time between the two approaches.\n"
        "- Present the results in an interactive web application."
    )

    st.subheader("Overview of the approaches")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Machine learning (handcrafted features)")
        st.markdown(
            "Features are designed by hand: HSV colour histograms, colour moments, "
            "HOG for edges and shape, LBP for texture, and Canny edge density. "
            "These form a 2,041-value vector that a **Logistic Regression** classifier reads. "
            "Each feature has a clear visual meaning, which makes the model easy to explain."
        )
    with right:
        st.markdown("#### Deep learning (automated features)")
        st.markdown(
            "A **simple CNN** receives the raw 128×128 image. Stacked convolution layers "
            "learn their own filters, such as edge, colour and shape detectors, during "
            "training. Nothing is hand-designed, so the network can find patterns that are "
            "hard to describe manually."
        )


def predict_page():
    st.title("🔮 Predict")
    st.write("Choose a traffic sign, then run both pipelines on the same image.")

    source = st.radio("Image source", ["Upload an image", "Select from gallery"], horizontal=True)
    image, true_label, image_name = None, None, None

    if source == "Upload an image":
        uploaded = st.file_uploader(
            "Upload a traffic sign image", type=ALLOWED_TYPES,
            key=f"uploader_{st.session_state.reset_count}")
        if uploaded is not None:
            image = inference.load_image(uploaded)
            image_name = uploaded.name
    else:
        samples = gallery_samples()
        if samples:
            options = {f"{class_name(label)} — {path.name}": (label, path)
                       for label, path in samples}
            choice = st.selectbox("Gallery sample", list(options.keys()))
            true_label, path = options[choice]
            image = inference.load_image(path)
            image_name = path.name
        else:
            st.info("No gallery samples found. Add PNG files to assets/samples/<label>/.")

    if image is None:
        st.info("Upload an image or choose a gallery sample to begin.")
        return

    left, right = st.columns([1, 2])
    with left:
        show_image(image, caption="Preview", width=260)
        run = st.button("Run ML + DL prediction", type="primary")
        if st.button("Reset / clear prediction"):
            reset_state()
            st.rerun()

    with right:
        if run:
            with st.spinner("Extracting features and running both models..."):
                result = compute_result(image, image_name, true_label)
            st.session_state.result = result
            st.session_state.history.append(history_row(result))
        st.caption("Results appear below once you press the button.")

    result = st.session_state.get("result")
    if result is None or result["image_key"] != image_key(image):
        st.info("Press **Run ML + DL prediction** to classify this image.")
        return

    st.divider()
    show_ml_section(result, image)
    st.divider()
    show_dl_section(result)
    st.divider()
    show_history()


def show_ml_section(result, image):
    st.header("1. Machine learning: handcrafted features")
    st.subheader("Feature visualization")
    maps = features.visualize(image)
    cols = st.columns(3)
    for i, (title, array) in enumerate(maps.items()):
        display = array if array.ndim == 3 else to_uint8(array)
        with cols[i % 3]:
            show_image(display, caption=title, width=200)
    vector_length = len(features.extract_handcrafted_features(image))
    st.caption(
        f"Feature vector length: {vector_length}. Colour histograms (HSV), colour moments "
        "(HSV and LAB), HOG (shape), LBP (texture), and Canny edge density."
    )
    prediction_card("ML prediction (Logistic Regression)", result["ml"], result["true_label"])


def show_dl_section(result):
    st.header("2. Deep learning: automated feature extraction")
    st.subheader("Learned CNN feature maps")
    st.caption("Outputs of the first convolution layer. Each map is one learned filter.")
    maps = result["feature_maps"]
    cols = st.columns(4)
    for i in range(min(8, maps.shape[-1])):
        with cols[i % 4]:
            show_image(to_uint8(maps[:, :, i]), caption=f"Filter {i + 1}", width=150)
    prediction_card("DL prediction (Simple CNN)", result["cnn"], result["true_label"])


def show_history():
    st.header("Prediction history")
    history = st.session_state.get("history", [])
    if not history:
        st.caption("No predictions yet.")
        return
    df = pd.DataFrame(history)
    st.dataframe(df)
    col1, col2 = st.columns(2)
    col1.download_button("Download history (CSV)", df.to_csv(index=False).encode("utf-8"),
                         file_name="prediction_history.csv", mime="text/csv")
    result = st.session_state.get("result")
    if result:
        payload = {k: v for k, v in result.items() if k not in ("feature_maps", "image_key")}
        col2.download_button("Download latest result (JSON)", json.dumps(payload, indent=2),
                             file_name="prediction_result.json", mime="application/json")


def comparison_page():
    st.title("⚖️ ML vs. DL Comparison")
    metrics = load_metrics()
    result = st.session_state.get("result")

    st.subheader("Side-by-side prediction results")
    if result is None:
        st.info("Run a prediction on the Predict page to compare both models on the same image.")
    else:
        st.caption(f"Image: {result['image_name']}")
        c1, c2 = st.columns(2)
        for col, key, title in [(c1, "ml", "Handcrafted + Logistic Regression"),
                                (c2, "cnn", "Simple CNN")]:
            with col:
                st.markdown(f"**{title}**")
                st.metric("Predicted class", result[key]["name"])
                st.metric("Confidence", f"{result[key]['confidence'] * 100:.1f}%")
                st.metric("Prediction time", f"{result[key]['time_ms']:.1f} ms")
        if result["ml"]["label"] == result["cnn"]["label"]:
            st.success("Both models predict the same class.")
        else:
            st.warning("The two models disagree on this image.")

    st.subheader("Prediction accuracy comparison (test set)")
    if metrics:
        table = model_table(metrics)
        st.dataframe(table)
        st.bar_chart(table.set_index("Model")[["Accuracy", "Macro F1"]])
    else:
        st.info("Add assets/metrics.json to show test-set accuracy.")

    st.subheader("Confidence score comparison")
    if result:
        st.bar_chart(pd.DataFrame(
            {"Confidence": [result["ml"]["confidence"], result["cnn"]["confidence"]]},
            index=["ML", "DL"]))
    else:
        st.caption("Available after a prediction.")

    st.subheader("Prediction time comparison")
    if result:
        st.bar_chart(pd.DataFrame(
            {"Time (ms)": [result["ml"]["time_ms"], result["cnn"]["time_ms"]]},
            index=["ML", "DL"]))
    if metrics:
        st.caption("Average time per test image, measured in the export step:")
        st.bar_chart(model_table(metrics).set_index("Model")[["Avg time (ms)"]])


def performance_page():
    st.title("📊 Model Performance")
    metrics = load_metrics()
    if not metrics:
        st.warning("No metrics file found. Run the export cell in Colab and place "
                   "metrics.json in the assets folder.")
        return

    keys = list(metrics["models"].keys())
    choice = st.radio("Model", keys, horizontal=True,
                      format_func=lambda k: metrics["models"][k]["name"])
    m = metrics["models"][choice]
    labels = metrics["class_names"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['accuracy'] * 100:.2f}%")
    c2.metric("Precision (macro)", f"{m['macro_precision']:.4f}")
    c3.metric("Recall (macro)", f"{m['macro_recall']:.4f}")
    c4.metric("F1-score (macro)", f"{m['macro_f1']:.4f}")

    st.subheader("Confusion matrix")
    fig = plot_confusion_matrix(np.array(m["confusion_matrix"]), labels)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification report")
    report = pd.DataFrame(m["per_class"]).rename(columns={
        "class": "Class", "precision": "Precision", "recall": "Recall",
        "f1": "F1-score", "support": "Support"})
    st.dataframe(report.round(4))

    col1, col2 = st.columns(2)
    col1.download_button("Download classification report (CSV)",
                         report.to_csv(index=False).encode("utf-8"),
                         file_name=f"{choice}_classification_report.csv", mime="text/csv")
    col2.download_button("Download performance report (JSON)",
                         json.dumps({choice: m}, indent=2),
                         file_name=f"{choice}_performance_report.json",
                         mime="application/json")


def gallery_page():
    st.title("🖼️ Traffic Sign Gallery")
    st.subheader("Traffic sign names and descriptions")
    st.dataframe(pd.DataFrame([{
        "Label": c["label"], "GTSRB ClassId": c["class_id"], "Name": c["name"],
        "Category": c["category"], "Description": c["description"]} for c in config.CLASSES]))

    tabs = st.tabs(config.CATEGORIES)
    for tab, category in zip(tabs, config.CATEGORIES):
        with tab:
            for c in [x for x in config.CLASSES if x["category"] == category]:
                st.markdown(f"#### {c['name']}")
                st.write(c["description"])
                files = gallery_files(c["label"])
                if files:
                    cols = st.columns(4)
                    for i, path in enumerate(files[:8]):
                        with cols[i % 4]:
                            show_image(path, width=150)
                else:
                    st.caption("No sample images yet.")
                st.divider()


def about_page():
    st.title("ℹ️ About Project")
    st.markdown(
        "**Traffic Sign Image Classification Using Handcrafted Features and Automated "
        "Feature Learning** is a computer graphics course project."
    )
    st.subheader("Dataset")
    st.markdown(
        "GTSRB (German Traffic Sign Recognition Benchmark), 10 selected classes. "
        "The official training folders are split into train and validation sets. "
        "The official test set is used for all reported results."
    )
    st.subheader("Methods")
    st.markdown(
        "- **Project 1:** handcrafted features (HSV histograms, colour moments, HOG, LBP, "
        "Canny edges) with a scaled Logistic Regression classifier.\n"
        "- **Project 2:** a simple CNN (three convolution blocks, dense head, softmax output) "
        "trained with data augmentation and early stopping."
    )
    st.subheader("Technology")
    st.markdown(
        "Python, TensorFlow/Keras, scikit-learn, scikit-image, OpenCV, Streamlit."
    )
