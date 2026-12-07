# ============================================================
# WEB APP EXPORT — paste as a NEW cell at the END of your Colab notebook
# and run it after the CNN and Logistic Regression cells have run.
# ============================================================
import json
import shutil
import sklearn
import time
from pathlib import Path

from PIL import Image
from sklearn.metrics import precision_recall_fscore_support

EXPORT_DIR = Path("/content/webapp_export")
(EXPORT_DIR / "models").mkdir(parents=True, exist_ok=True)
(EXPORT_DIR / "assets" / "samples").mkdir(parents=True, exist_ok=True)
N_CLASSES = len(class_names)
LABELS = list(range(N_CLASSES))


def summarize_model(name, y_true, y_pred, avg_ms):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    return {
        "name": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "avg_time_ms": float(avg_ms),
        "per_class": [
            {"class": c, "precision": float(a), "recall": float(b), "f1": float(d), "support": int(e)}
            for c, a, b, d, e in zip(class_names, p, r, f, s)
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


# 1) Average per-image time (feature extraction + prediction) on 200 test images
sample_paths = list(test_paths[:200])
t0 = time.perf_counter()
for path in sample_paths:
    feats = extract_handcrafted_features(path)
    handcrafted_logistic_regression_model.predict_proba(feats.reshape(1, -1))
ml_ms = (time.perf_counter() - t0) / len(sample_paths) * 1000

t0 = time.perf_counter()
for path in sample_paths:
    img, _ = decode_and_resize_image(tf.constant(str(path)), tf.constant(0))
    traffic_sign_cnn_model.predict(tf.expand_dims(img, 0), verbose=0)
cnn_ms = (time.perf_counter() - t0) / len(sample_paths) * 1000

# 2) Metrics on the official test set (the same predictions shown in your report)
metrics = {
    "class_names": class_names,
    "test_samples": int(len(test_labels)),
    "sklearn_version": sklearn.__version__,
    "tensorflow_version": tf.__version__,
    "models": {
        "ml": summarize_model("Handcrafted + Logistic Regression",
                              test_labels, logistic_regression_predictions, ml_ms),
        "cnn": summarize_model("Simple CNN", test_labels, cnn_predictions, cnn_ms),
    },
}
(EXPORT_DIR / "assets" / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("ML:  accuracy", round(metrics["models"]["ml"]["accuracy"], 4),
      "| macro F1", round(metrics["models"]["ml"]["macro_f1"], 4))
print("CNN: accuracy", round(metrics["models"]["cnn"]["accuracy"], 4),
      "| macro F1", round(metrics["models"]["cnn"]["macro_f1"], 4))

# 3) Gallery samples: 6 test images per class, saved as PNG in assets/samples/<label>/
for label in LABELS:
    out_dir = EXPORT_DIR / "assets" / "samples" / str(label)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = test_df[test_df["label"] == label].sample(min(6, (test_df["label"] == label).sum()),
                                                     random_state=SEED)
    for i, path in enumerate(rows["image_path"]):
        Image.open(path).convert("RGB").save(out_dir / f"sample_{i + 1}.png")

# 4) Models
shutil.copy(logistic_regression_model_path, EXPORT_DIR / "models" / "traffic_sign_handcrafted_logistic_regression.joblib")
shutil.copy(cnn_model_path, EXPORT_DIR / "models" / "traffic_sign_simple_cnn.keras")

# 5) Zip and download
shutil.make_archive("/content/webapp_export", "zip", EXPORT_DIR)
from google.colab import files
files.download("/content/webapp_export.zip")
print("Done. Unzip webapp_export.zip and copy its contents into your traffic_sign_app folder.")
