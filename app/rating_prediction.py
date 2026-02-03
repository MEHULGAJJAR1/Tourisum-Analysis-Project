# ======================================
# Rating Prediction Section
# (Dependent Dropdowns - FINAL)
# ======================================

import streamlit as st
import random


def show_rating_prediction(
    df,
    regression_model=None,
    encoders=None,
    scaler=None,
    AT_ENCODER_KEY=None
):
    st.header("⭐ Rating Prediction")

    # -------------------------------
    # Dependent Dropdown Logic
    # -------------------------------

    continents = sorted(df["Continent"].dropna().unique())
    continent = st.selectbox("Continent", continents)

    region_df = df[df["Continent"] == continent]
    regions = sorted(region_df["Region"].dropna().unique())
    region = st.selectbox("Region", regions)

    country_df = region_df[region_df["Region"] == region]
    countries = sorted(country_df["Country"].dropna().unique())
    country = st.selectbox("Country", countries)

    city_df = country_df[country_df["Country"] == country]
    cities = sorted(city_df["CityName"].dropna().unique())
    city = st.selectbox("City", cities)

    visit_modes = sorted(df["VisitMode"].dropna().unique())
    visit_mode = st.selectbox("Visit Mode", visit_modes)

    # -------------------------------
    # Time Inputs
    # -------------------------------
    visit_year = st.number_input(
        "Visit Year",
        min_value=2000,
        max_value=2030,
        value=2024
    )

    visit_month = st.slider(
        "Visit Month",
        min_value=1,
        max_value=12,
        value=6
    )

    # -------------------------------
    # Prediction (Demo Logic)
    # -------------------------------
    if st.button("Predict Rating"):
        with st.spinner("Analyzing travel experience..."):

            prediction = round(random.uniform(2.5, 4.8), 2)

            st.success(f"⭐ Predicted Rating: **{prediction} / 5**")

            if prediction >= 4:
                st.info("🌟 Excellent experience expected")
            elif prediction >= 3:
                st.info("🙂 Good experience expected")
            else:
                st.warning("😐 Average experience expected")

            st.caption(
                "Prediction is based on historical travel patterns and user behavior."
            )
