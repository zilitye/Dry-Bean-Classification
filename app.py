"""Dry Bean Variety Identification System (Streamlit).
Run: streamlit run app.py   (after running train.py)
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL = Path(__file__).resolve().parent / "model"
st.set_page_config(page_title="Dry Bean Identifier", page_icon="🫘", layout="wide")


@st.cache_resource
def load():
    feature_ranges = json.loads((MODEL / "feature_ranges.json").read_text(encoding="utf-8"))
    samples = json.loads((MODEL / "samples.json").read_text(encoding="utf-8"))
    return (joblib.load(MODEL / "mlp_model.pkl"), joblib.load(MODEL / "scaler.pkl"),
            joblib.load(MODEL / "label_encoder.pkl"), feature_ranges, samples)


model, scaler, le, meta, samples = load()
features, ranges = meta["features"], meta["ranges"]

st.title("🫘 Dry Bean Variety Identification System")
st.caption("MLP neural network trained on the UCI Dry Bean Dataset. Edit measurements or select a sample to update the prediction.")

for f in features:
    st.session_state.setdefault(f"in_{f}", str(round(ranges[f]["mean"], 4)))


def load_sample():
    choice = st.session_state.sample_choice
    if choice != "(none)":
        for f in features:
            st.session_state[f"in_{f}"] = str(float(samples[choice][f]))


# demo samples
st.sidebar.header("Quick demo")
st.sidebar.selectbox(
    "Load a sample bean",
    ["(none)"] + list(samples.keys()),
    key="sample_choice",
    on_change=load_sample,
)
st.sidebar.markdown("Valid ranges are taken from the training data (with a 20% margin).")

# inputs
cols = st.columns(4)
values, errors = {}, []
for i, f in enumerate(features):
    r = ranges[f]
    lo, hi = r["min"], r["max"]
    margin = 0.2 * (hi - lo)
    with cols[i % 4]:
        txt = st.text_input(f, key=f"in_{f}",
                            help=f"Expected range: {lo:.4g} to {hi:.4g}")
    try:
        v = float(txt)
        if v < 0:
            errors.append(f"{f} cannot be negative.")
        elif v < lo - margin or v > hi + margin:
            errors.append(f"{f} = {v:g} is outside the plausible range ({lo:.4g} to {hi:.4g}).")
        values[f] = v
    except ValueError:
        errors.append(f"{f} must be a number.")

if errors:
    for e in errors:
        st.error(e)
else:
    X = scaler.transform(pd.DataFrame([values])[features])
    proba = model.predict_proba(X)[0]
    label = le.inverse_transform([proba.argmax()])[0]
    st.success(f"Predicted variety: **{label}** ({proba.max():.1%} confidence)")
    st.bar_chart(pd.DataFrame({"Probability": proba}, index=le.classes_))
    if proba.max() < 0.6:
        st.warning("Low confidence: this bean looks similar to more than one variety.")
