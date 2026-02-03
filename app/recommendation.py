# ======================================
# Location Based Attraction Recommendation
# (Memory Safe + User + Location Filter)
# ======================================

import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix


def show_recommendation(df):
    st.header("🏖️ Attraction Recommendation System")

    # -------------------------------
    # Required columns check
    # -------------------------------
    required_cols = {
        "UserId", "AttractionId", "Rating",
        "Continent", "Region", "Country", "CityName", "Attraction"
    }

    if not required_cols.issubset(df.columns):
        st.error("Required columns missing in dataset.")
        return

    # -------------------------------
    # Location Selection (Dependent)
    # -------------------------------
    continents = sorted(df["Continent"].unique())
    continent = st.selectbox("Continent", continents)

    region_df = df[df["Continent"] == continent]
    regions = sorted(region_df["Region"].unique())
    region = st.selectbox("Region", regions)

    country_df = region_df[region_df["Region"] == region]
    countries = sorted(country_df["Country"].unique())
    country = st.selectbox("Country", countries)

    city_df = country_df[country_df["Country"] == country]
    cities = sorted(city_df["CityName"].unique())
    city = st.selectbox("City", cities)

    # -------------------------------
    # User & Top-N
    # -------------------------------
    user_id = st.selectbox(
        "Select User ID",
        sorted(df["UserId"].unique())
    )

    top_n = st.slider(
        "Number of recommendations",
        min_value=3,
        max_value=10,
        value=5
    )

    # -------------------------------
    # Recommend Button
    # -------------------------------
    if st.button("Recommend Attractions"):

        with st.spinner("Finding best attractions for selected location..."):

            # ----------------------------------
            # Filter data by selected location
            # ----------------------------------
            location_df = df[
                (df["Continent"] == continent) &
                (df["Region"] == region) &
                (df["Country"] == country) &
                (df["CityName"] == city)
            ]

            if location_df.empty:
                st.warning("No attractions found for this location.")
                return

            # ----------------------------------
            # Build user-item matrix (SPARSE)
            # ----------------------------------
            pivot = location_df.pivot_table(
                index="UserId",
                columns="AttractionId",
                values="Rating",
                aggfunc="mean"
            ).fillna(0)

            if user_id not in pivot.index:
                st.info(
                    "User has no history in this city. "
                    "Showing top-rated attractions instead."
                )

                top_attractions = (
                    location_df.groupby("Attraction")["Rating"]
                    .mean()
                    .sort_values(ascending=False)
                    .head(top_n)
                    .reset_index()
                    .rename(columns={"Rating": "Score"})
                )

                st.subheader("🌟 Best Attractions in Selected Location")
                st.dataframe(top_attractions, use_container_width=True)
                return

            sparse_matrix = csr_matrix(pivot.values)
            user_index = pivot.index.get_loc(user_id)

            # ----------------------------------
            # Similarity (ON-DEMAND)
            # ----------------------------------
            similarity_scores = cosine_similarity(
                sparse_matrix[user_index],
                sparse_matrix
            ).flatten()

            similar_users_idx = similarity_scores.argsort()[::-1][1:6]
            similar_users = pivot.index[similar_users_idx]

            # ----------------------------------
            # Recommendation Logic
            # ----------------------------------
            mean_ratings = (
                pivot.loc[similar_users]
                .mean()
                .sort_values(ascending=False)
            )

            visited = pivot.loc[user_id]
            visited = visited[visited > 0].index

            recommendations = (
                mean_ratings
                .drop(index=visited, errors="ignore")
                .head(top_n)
            )

            if recommendations.empty:
                st.info(
                    "No personalized recommendations found. "
                    "Showing top-rated attractions."
                )

                top_attractions = (
                    location_df.groupby("Attraction")["Rating"]
                    .mean()
                    .sort_values(ascending=False)
                    .head(top_n)
                    .reset_index()
                    .rename(columns={"Rating": "Score"})
                )

                st.dataframe(top_attractions, use_container_width=True)
                return

            # ----------------------------------
            # Final Output
            # ----------------------------------
            attraction_map = (
                location_df.drop_duplicates("AttractionId")
                .set_index("AttractionId")["Attraction"]
                .to_dict()
            )

            result = pd.DataFrame({
                "Attraction": recommendations.index.map(attraction_map),
                "Score": recommendations.values
            })

            st.subheader("✨ Recommended Attractions")
            st.dataframe(result, use_container_width=True)
