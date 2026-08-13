"""Streamlit interface for the educational diabetes risk model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from train_model import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"

st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("Model file not found. Run train_model.py first.")
        st.stop()
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


DEFAULTS = {
    "chol": 204.0,
    "stab.glu": 89.0,
    "hdl": 46.0,
    "ratio": 4.2,
    "age": 45.0,
    "height": 66.0,
    "weight": 172.5,
    "bp.1s": 136.0,
    "bp.1d": 82.0,
    "waist": 37.0,
    "hip": 42.0,
    "time.ppn": 240.0,
}

st.title("Diabetes Risk Predictor")
st.caption("Educational demo using the supplied diabetes dataset")
st.warning(
    "This tool is not a medical device and cannot diagnose diabetes. "
    "Discuss results or symptoms with a qualified clinician."
)

st.write(
    "The model estimates the chance that a record belongs to the dataset's "
    "**elevated-HbA1c group** (HbA1c ≥ 6.5%). HbA1c is deliberately excluded "
    "from the model inputs, so the prediction is not a diagnosis."
)

with st.form("prediction_form"):
    st.subheader("Patient measurements")
    left, right = st.columns(2)
    values: dict[str, float | str] = {}
    for index, feature in enumerate(NUMERIC_FEATURES):
        column = left if index % 2 == 0 else right
        with column:
            values[feature] = st.number_input(
                feature.replace(".", " ").replace("stab", "stable").title(),
                value=float(DEFAULTS[feature]),
            )

    values["gender"] = st.selectbox("Gender", ["female", "male"])
    values["frame"] = st.selectbox("Body frame", ["small", "medium", "large"])
    submitted = st.form_submit_button("Estimate risk", type="primary")

if submitted:
    model = load_model()
    input_frame = pd.DataFrame([{feature: values[feature] for feature in FEATURES}])
    probability = float(model.predict_proba(input_frame)[0, 1])
    predicted_class = int(probability >= 0.5)

    st.subheader("Result")
    st.metric("Estimated elevated-HbA1c risk", f"{probability:.1%}")
    if predicted_class:
        st.error("The model classifies this input as higher risk in this dataset.")
    else:
        st.success("The model classifies this input as lower risk in this dataset.")
    st.caption("The 50% classification cutoff is for this demo only; it is not clinical guidance.")

metrics = load_metrics()
with st.expander("Model details"):
    st.write("Algorithm: class-balanced logistic regression with missing-value handling.")
    if metrics:
        first, second, third = st.columns(3)
        first.metric("Training rows", metrics["training_rows"])
        second.metric("Test accuracy", f"{metrics['accuracy']:.1%}")
        third.metric("Test ROC-AUC", f"{metrics['roc_auc']:.3f}")
        st.caption(
            f"Target: {metrics['target_definition']}; "
            f"positive records: {metrics['positive_class_rows']}."
        )
