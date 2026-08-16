import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_auc_score, confusion_matrix,
    classification_report
)

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "model"
RESULTS_DIR = BASE / "results"

st.set_page_config(
    page_title="Steel Plate Fault Classifier",
    page_icon="🔩",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    feature_names = json.loads((MODEL_DIR / "feature_names.json").read_text())
    class_names = json.loads((MODEL_DIR / "class_names.json").read_text())
    models = {}
    for path in sorted(MODEL_DIR.glob("*.joblib")):
        models[path.stem] = joblib.load(path)
    return feature_names, class_names, models

def normalize_target(series, class_names):
    s = series.copy()
    # Numeric UCI labels 1..7
    if pd.api.types.is_numeric_dtype(s):
        vals = set(pd.Series(s).dropna().astype(int).unique())
        if vals.issubset(set(range(1, len(class_names) + 1))):
            return s.astype(int).map({i + 1: name for i, name in enumerate(class_names)})
    return s.astype(str).str.strip()

def calculate_metrics(model, X, y, class_names):
    pred = model.predict(X)
    out = {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, average="weighted", zero_division=0),
        "Recall": recall_score(y, pred, average="weighted", zero_division=0),
        "F1": f1_score(y, pred, average="weighted", zero_division=0),
        "MCC": matthews_corrcoef(y, pred)
    }
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        try:
            out["AUC"] = roc_auc_score(
                y, proba, multi_class="ovr", average="weighted",
                labels=list(model.classes_)
            )
        except ValueError:
            out["AUC"] = np.nan
    else:
        out["AUC"] = np.nan
    return out, pred

st.title("🔩 Steel Plate Fault Classification")
st.caption(
    "BITS Pilani M.Tech AIML — Assignment 2 | "
    "Seven-class classification using five required ML models"
)

feature_names, class_names, models = load_artifacts()

if not models:
    st.error("No trained model files found. Run train_models.py first.")
    st.stop()

st.sidebar.header("Model & Data")
selected = st.sidebar.selectbox(
    "Select classification model",
    list(models.keys())
)

uploaded = st.sidebar.file_uploader(
    "Upload test CSV",
    type=["csv"],
    help="For evaluation, include a target column named target, Class, or class."
)

st.sidebar.info(
    "The repository contains a held-out test_data.csv generated from the same "
    "stratified 70/15/15 split used by the training pipeline."
)

# Stored test results
stored_path = RESULTS_DIR / "test_results.csv"
if stored_path.exists():
    stored = pd.read_csv(stored_path)
    row = stored.loc[stored["Model"] == selected]
    if not row.empty:
        st.subheader("Held-out Test Performance")
        cols = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
        metric_cols = st.columns(6)
        for col, value in zip(metric_cols, cols):
            metric_cols[cols.index(value)].metric(value, f"{float(row.iloc[0][value]):.4f}")

if uploaded is None:
    default_path = BASE / "data" / "test_data.csv"
    if default_path.exists():
        df = pd.read_csv(default_path)
        st.info("No upload selected. Showing the repository test_data.csv.")
    else:
        st.warning("Upload a labeled test CSV to evaluate the selected model.")
        st.stop()
else:
    df = pd.read_csv(uploaded)

st.subheader("Uploaded / Test Data Preview")
st.dataframe(df.head(10), use_container_width=True)

target_col = next(
    (c for c in ["target", "Class", "class", "Target"] if c in df.columns),
    None
)

missing = [c for c in feature_names if c not in df.columns]
if missing:
    st.error(f"Missing feature columns: {missing}")
    st.stop()

X = df[feature_names].apply(pd.to_numeric, errors="coerce")
if X.isna().any().any():
    st.error("One or more feature columns contain non-numeric or missing values.")
    st.stop()

model = models[selected]
pred = model.predict(X)

st.subheader("Predictions")
prediction_df = df[feature_names].copy()
prediction_df["Predicted_Fault"] = pred
st.dataframe(prediction_df, use_container_width=True)

if target_col is not None:
    y = normalize_target(df[target_col], class_names)

    if not set(y.dropna().unique()).issubset(set(class_names)):
        st.error(f"Target values must map to: {class_names}")
        st.stop()

    metrics, pred = calculate_metrics(model, X, y, class_names)

    st.subheader("Evaluation Metrics on Uploaded Test Data")
    mcols = st.columns(6)
    for i, name in enumerate(["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]):
        value = metrics[name]
        mcols[i].metric(name, "N/A" if pd.isna(value) else f"{value:.4f}")

    st.subheader("Classification Report")
    report = classification_report(
        y, pred, labels=class_names, zero_division=0, output_dict=True
    )
    st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y, pred, labels=class_names)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    st.dataframe(cm_df, use_container_width=True)

st.divider()
st.caption(
    "Dataset: Steel Plates Faults, UCI Machine Learning Repository. "
    "The application is designed specifically for this assignment and uses "
    "a custom split, model configuration and interface."
)
