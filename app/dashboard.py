# ======================================
# Dashboard Section (CLEAN & POLISHED UI)
# ======================================

import streamlit as st
import pandas as pd


def show_dashboard(df, AT_COL):
    # -------------------------------
    # Header
    # -------------------------------
    st.markdown("## 📊 Dashboard Overview")
    st.markdown(
        "Quick insights into user behavior, ratings, and travel patterns."
    )
    st.markdown("---")

    # -------------------------------
    # KPI METRICS (Cards Style)
    # -------------------------------
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        label="👤 Total Users",
        value=f"{df['UserId'].nunique():,}"
    )

    col2.metric(
        label="🏖️ Total Attractions",
        value=df["AttractionId"].nunique()
    )

    col3.metric(
        label="⭐ Average Rating",
        value=round(df["Rating"].mean(), 2)
    )

    col4.metric(
        label="🧳 Visit Modes",
        value=df["VisitMode"].nunique()
    )

    st.markdown("---")

    # -------------------------------
    # Rating Distribution
    # -------------------------------
    st.markdown("### ⭐ Rating Distribution")
    st.caption("Distribution of user ratings across all attractions")

    rating_counts = (
        df["Rating"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(rating_counts, use_container_width=True)

    st.markdown("---")

    # -------------------------------
    # Attraction Type Distribution
    # -------------------------------
    st.markdown("### 🏖️ Top Attraction Types")
    st.caption("Most popular attraction categories")

    if AT_COL is not None:
        attraction_counts = (
            df[AT_COL]
            .value_counts()
            .head(10)
        )

        st.bar_chart(attraction_counts, use_container_width=True)
    else:
        st.info("Attraction type data not available.")

    st.markdown("---")

    # -------------------------------
    # Visit Mode Distribution
    # -------------------------------
    st.markdown("### 🧳 Visit Mode Distribution")
    st.caption("How users prefer to travel")

    visit_mode_counts = df["VisitMode"].value_counts()
    st.bar_chart(visit_mode_counts, use_container_width=True)

    st.markdown("---")

    # -------------------------------
    # Region-wise Average Rating
    # -------------------------------
    if "Region" in df.columns:
        st.markdown("### 🌍 Top Regions by Average Rating")
        st.caption("Regions ranked by average user satisfaction")

        region_rating = (
            df.groupby("Region")["Rating"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
        )

        st.bar_chart(region_rating, use_container_width=True)

    # -------------------------------
    # Footer Note
    # -------------------------------
    st.markdown("---")
    st.caption(
        "Dashboard provides a high-level summary of tourism experience data."
    )
