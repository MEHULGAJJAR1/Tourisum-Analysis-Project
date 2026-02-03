# ======================================
# Central Data & Model Loader
# ======================================

import pandas as pd
import pickle
import streamlit as st


# --------------------------------------
# Load Final Processed Dataset
# --------------------------------------
@st.cache_data(show_spinner=False)
def load_data():
    """
    Loads final merged dataset
    """
    return pd.read_csv("../data/processed/final_merged_data.csv")


# --------------------------------------
# Load Trained Models & Objects
# (NO cache → memory safe)
# --------------------------------------
def load_models():
    """
    Loads trained ML models and preprocessing objects
    """
    models = {}

    with st.spinner("Loading trained models..."):
        models["regression"] = pickle.load(
            open("../models/regression_model.pkl", "rb")
        )

        models["classification"] = pickle.load(
            open("../models/classification_model.pkl", "rb")
        )

        models["encoders"] = pickle.load(
            open("../models/label_encoders.pkl", "rb")
        )

        models["scaler"] = pickle.load(
            open("../models/scaler.pkl", "rb")
        )

    return models


# --------------------------------------
# Detect Attraction Type Column (DATA)
# --------------------------------------
def detect_attraction_type_column(df):
    """
    Detects attraction type column name in dataset
    """
    if "AttractionType" in df.columns:
        return "AttractionType"
    elif "AttractionType_x" in df.columns:
        return "AttractionType_x"
    elif "AttractionType_y" in df.columns:
        return "AttractionType_y"
    else:
        return None


# --------------------------------------
# Detect Attraction Type Encoder Key
# --------------------------------------
def detect_attraction_type_encoder(encoders):
    """
    Detects attraction type encoder key
    """
    if "AttractionType" in encoders:
        return "AttractionType"
    elif "AttractionType_x" in encoders:
        return "AttractionType_x"
    elif "AttractionType_y" in encoders:
        return "AttractionType_y"
    else:
        return None
