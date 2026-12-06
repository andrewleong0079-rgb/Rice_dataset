"""
Paddy Yield Predictor - Streamlit demo app (AIT201 Group Project)

Run from the Project folder:
    streamlit run app.py

The app only LOADS the models saved by regression.ipynb and classification.ipynb
(no training here), so predictions are instant.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent                 # the Project folder (where app.py is)
CATEGORIES = ["Agriblock", "Variety", "Soil Types", "Nursery"]


@st.cache_resource                           # load the models once, not on every click
def load_models():
    reg = joblib.load(BASE / "models" / "regression_model.pkl")
    clf = joblib.load(BASE / "models" / "classification_model.pkl")
    with open(BASE / "models" / "class_cutoffs.json") as f:
        cutoffs = json.load(f)
    return reg, clf, cutoffs


@st.cache_data                               # read the dropdown options once
def load_options():
    df = pd.read_csv(BASE / "data" / "paddy_selected.csv")
    return {col: sorted(df[col].unique()) for col in CATEGORIES}


def make_input_row(farm, options, features):
    """Turn the farm details into exactly the columns a saved model was trained on."""
    row = dict(farm)                                         # text columns (for CatBoost)
    for col in CATEGORIES:                                   # one-hot columns (for scikit-learn models)
        for value in options[col]:
            row[f"{col}_{value}"] = int(farm[col] == value)
    return pd.DataFrame([row])[features]


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Paddy Yield Predictor", page_icon="🌾")
st.title("🌾 Paddy Yield Predictor")
st.write("Enter a farm's details to predict its paddy yield and productivity.")

try:
    reg, clf, cutoffs = load_models()
except FileNotFoundError:
    st.error("Saved models not found. Run regression.ipynb and classification.ipynb first.")
    st.stop()
options = load_options()

# ---------------------------------------------------------------- inputs
col1, col2 = st.columns(2)
with col1:
    hectares = st.selectbox("Farm size (hectares)", [1, 2, 3, 4, 5, 6], index=2)
    agriblock = st.selectbox("Agriblock", options["Agriblock"])
    variety = st.selectbox("Variety", options["Variety"])
with col2:
    soil = st.selectbox("Soil type", options["Soil Types"])
    nursery = st.selectbox("Nursery type", options["Nursery"])

farm = {"Hectares": hectares, "Agriblock": agriblock, "Variety": variety,
        "Soil Types": soil, "Nursery": nursery}

# ---------------------------------------------------------------- predictions
yield_per_ha = float(reg["model"].predict(make_input_row(farm, options, reg["features"]))[0])
total_yield = yield_per_ha * hectares
productivity = str(pd.Series(clf["model"].predict(make_input_row(farm, options, clf["features"]))).iloc[0])

st.subheader("Prediction")
m1, m2, m3 = st.columns(3)
m1.metric("Yield per hectare", f"{yield_per_ha:,.0f} kg/ha")
m2.metric("Total yield", f"{total_yield:,.0f} kg")
m3.metric("Productivity", productivity)

st.caption(
    f"Productivity classes: Low below {cutoffs['low_below']:,.0f} kg/ha · "
    f"Medium {cutoffs['low_below']:,.0f}–{cutoffs['high_above']:,.0f} kg/ha · "
    f"High above {cutoffs['high_above']:,.0f} kg/ha. "
    f"Models: {reg['name']} (yield) and {clf['name']} (productivity). "
    "Typical error of the yield prediction: about 170 kg/ha (2.8%)."
)
