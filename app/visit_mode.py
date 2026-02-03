# ======================================
# Visit Mode Prediction Section
# (Dependent Dropdowns + Encoder Safe)
# ======================================

import streamlit as st


def show_visit_mode_prediction(
    df,
    classification_model,
    encoders,
    scaler=None,
    AT_ENCODER_KEY=None
):
    st.header("🧳 Visit Mode Prediction")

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
    # Prediction (Encoder Safe)
    # -------------------------------
    if st.button("Predict Visit Mode"):

        # ---- Encoder safety checks ----
        if continent not in encoders["Continent"].classes_:
            st.error(f"Continent '{continent}' was not seen during model training.")
            return

        if region not in encoders["Region"].classes_:
            st.error(f"Region '{region}' was not seen during model training.")
            return

        if country not in encoders["Country"].classes_:
            st.error(f"Country '{country}' was not seen during model training.")
            return

        if city not in encoders["CityName"].classes_:
            st.error(f"City '{city}' was not seen during model training.")
            return

        with st.spinner("Predicting visit mode..."):

            X_input = [[
                visit_year,
                visit_month,
                encoders["Continent"].transform([continent])[0],
                encoders["Region"].transform([region])[0],
                encoders["Country"].transform([country])[0],
                encoders["CityName"].transform([city])[0],
                df["Rating"].mean()
            ]]

            pred = classification_model.predict(X_input)[0]
            visit_mode = encoders["VisitMode"].inverse_transform([pred])[0]

            st.success(
                f"🧍 Predicted Visit Mode: **{visit_mode}**"
            )
