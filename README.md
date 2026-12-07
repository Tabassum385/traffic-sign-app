# Traffic Sign Recognition Web App

Streamlit dashboard for the ML (handcrafted features + Logistic Regression) vs. DL (CNN) traffic sign project.

## Folder layout

```
traffic_sign_app/
├── app.py                # entry point and navigation
├── views.py              # all pages
├── inference.py          # model loading and prediction
├── features.py           # handcrafted features (same as notebook)
├── config.py             # paths, class names, descriptions
├── colab_export_cell.py  # paste into Colab to create the files below
├── requirements.txt
├── models/
│   ├── traffic_sign_handcrafted_logistic_regression.joblib
│   └── traffic_sign_simple_cnn.keras
└── assets/
    ├── metrics.json
    └── samples/
        ├── 0/ ... 9/     # PNG gallery images per class
```

## 1. Create the files from Colab

1. Open your notebook and add a new cell at the end.
2. Paste the contents of `colab_export_cell.py` and run it.
3. Download `webapp_export.zip` and unzip it.
4. Copy its `models/` and `assets/` folders into this project, replacing the empty ones.

## 2. Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## 3. Deploy free on Streamlit Community Cloud

1. Create a GitHub repository and push this whole folder to it. Do not push a folder inside a folder.
2. Go to https://share.streamlit.io, sign in with GitHub, and click **Create app**.
3. Choose your repository, branch `main`, and main file `app.py`.
4. Under **Advanced settings**, select Python 3.11 or 3.12.
5. Click **Deploy**. The first build takes a few minutes because TensorFlow is large.

## Troubleshooting

- **`ModuleNotFoundError: cuml`** when loading the joblib model: the Colab GPU accelerator wrapped scikit-learn objects. Re-run the Logistic Regression training cell in a Colab session without `%load_ext cuml.accel`, then export again.
- **Version warnings or errors when loading the model**: `requirements.txt` pins `scikit-learn==1.6.1`. Check the `sklearn_version` value in `assets/metrics.json` and set the same version in `requirements.txt`.
- **Gallery is empty**: confirm the PNG files are in `assets/samples/0` through `assets/samples/9`.
- **Performance page warns about missing metrics**: confirm `assets/metrics.json` exists.
