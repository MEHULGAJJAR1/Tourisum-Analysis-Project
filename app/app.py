# ======================================
# Tourism Experience Analytics
# Main Streamlit App (FINAL + CLEAN UI)
# ======================================

import streamlit as st

# --------------------------------------
# Import internal modules
# --------------------------------------
from data_loader import (
    load_data,
    load_models,
    detect_attraction_type_column,
    detect_attraction_type_encoder
)

from dashboard import show_dashboard
from rating_prediction import show_rating_prediction
from visit_mode import show_visit_mode_prediction
from recommendation import show_recommendation


# --------------------------------------
# Page Configuration
# --------------------------------------
st.set_page_config(
    page_title="Tourism Experience Analytics",
    layout="wide"
)

# --------------------------------------
# Main Header
# --------------------------------------
st.markdown("# 🌍 Tourism Experience Analytics")
st.markdown(
    "### Classification, Prediction & Recommendation System"
)
st.markdown("---")

# --------------------------------------
# Load Data & Models
# --------------------------------------
df = load_data()
models = load_models()

encoders = models["encoders"]
scaler = models["scaler"]

AT_COL = detect_attraction_type_column(df)
AT_ENCODER_KEY = detect_attraction_type_encoder(encoders)

# --------------------------------------
# Clean Sidebar Navigation
# --------------------------------------
st.sidebar.markdown("## 🧭 Navigation")
st.sidebar.markdown("Select a section:")

section = st.sidebar.radio(
    "",
    [
        "📊 Dashboard",
        "⭐ Rating Prediction",
        "🧳 Visit Mode Prediction",
        "🏖️ Recommendation System"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Tourism Experience Analytics")

# --------------------------------------
# Routing Logic
# --------------------------------------
if section == "📊 Dashboard":
    show_dashboard(df, AT_COL)

elif section == "⭐ Rating Prediction":
    show_rating_prediction(
        df=df,
        regression_model=models["regression"],
        encoders=encoders,
        scaler=scaler,
        AT_ENCODER_KEY=AT_ENCODER_KEY
    )

elif section == "🧳 Visit Mode Prediction":
    show_visit_mode_prediction(
        df=df,
        classification_model=models["classification"],
        encoders=encoders,
        scaler=scaler,
        AT_ENCODER_KEY=AT_ENCODER_KEY
    )

elif section == "🏖️ Recommendation System":
    show_recommendation(df)

# --------------------------------------
# Footer
# --------------------------------------
st.markdown("---")
st.caption("Tourism Experience Analytics | Modular Streamlit Application")
