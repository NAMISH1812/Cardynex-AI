import sys
import os

BASE_DIR = os.path.dirname(
    os.path.dirname(__file__)
)

sys.path.append(BASE_DIR)

import streamlit as st
import numpy as np
import pandas as pd
import joblib

from src.profile_manager import (
    save_health_record
)
from src.alert_manager import (
    create_alert
)

# -----------------------------
# Load Models Once
# -----------------------------

hazard_model_path = os.path.join(
    BASE_DIR,
    "models",
    "random_forest.pkl"
)

decision_model_path = os.path.join(
    BASE_DIR,
    "models",
    "decision_random_forest.pkl"
)

hazard_model = joblib.load(
    hazard_model_path
)

decision_model = joblib.load(
    decision_model_path
)

# -----------------------------
# Health Checkup Page
# -----------------------------

def show_health_checkup():

    # -----------------------------
    # Page Hero
    # -----------------------------

    st.markdown(
        """
        <div style='padding: 28px 0 8px 0;'>
            <h1 style='
                margin: 0 0 6px 0;
                font-size: 36px;
                font-weight: 800;
                letter-spacing: -0.5px;
            '>🩺 AI Health Checkup</h1>
            <p style='margin:0; color:#9CA3AF; font-size:15px;'>
                Enter your health metrics for AI-powered cardiovascular risk analysis.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # -----------------------------
    # Input Section Header
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:16px;'>📋 Health Metrics Input</p>",
        unsafe_allow_html=True
    )

    # -----------------------------
    # User Inputs
    # -----------------------------

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown(
                "<p style='font-size:12px; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>👤 Patient Profile</p>",
                unsafe_allow_html=True
            )

            age = st.slider(
                "Age",
                20,
                90,
                55
            )

            sex_option = st.selectbox(
                "Sex",
                ["Female", "Male"]
            )

            exang_option = st.selectbox(
                "Exercise-Induced Angina",
                ["No", "Yes"]
            )

            oldpeak = st.slider(
                "Oldpeak (ST Depression)",
                0.0,
                6.0,
                1.5
            )

    with col2:

        with st.container(border=True):

            st.markdown(
                "<p style='font-size:12px; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>❤️ Vital Signs</p>",
                unsafe_allow_html=True
            )

            heart_rate = st.slider(
                "Heart Rate (bpm)",
                40,
                200,
                120
            )

            blood_pressure = st.slider(
                "Blood Pressure (mmHg)",
                80,
                200,
                140
            )

            cholesterol = st.slider(
                "Cholesterol (mg/dL)",
                100,
                400,
                240
            )

    # -----------------------------
    # Convert Inputs
    # -----------------------------

    sex = 1 if sex_option == "Male" else 0

    exang = 1 if exang_option == "Yes" else 0

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # -----------------------------
    # Analyze Button
    # -----------------------------

    if st.button(
        "🔍  Run AI Health Analysis",
        use_container_width=True,
        type="primary"
    ):

        # -----------------------------
        # Create Input Array
        # -----------------------------

        wearable_data = np.array([
            [
                age,
                sex,
                blood_pressure,
                cholesterol,
                heart_rate,
                exang,
                oldpeak
            ]
        ])

        # -----------------------------
        # Hazard Prediction
        # -----------------------------

        risk_probability = (
            hazard_model
            .predict_proba(wearable_data)[0][1]
        )

        # -----------------------------
        # Decision Model Input
        # -----------------------------

        decision_input = pd.DataFrame({

            'heart_rate': [heart_rate],

            'blood_pressure': [blood_pressure],

            'cholesterol': [cholesterol],

            'risk_probability': [
                risk_probability
            ]
        })

        # -----------------------------
        # Decision Prediction
        # -----------------------------

        decision_prediction = (
            decision_model.predict(
                decision_input
            )[0]
        )

        # -----------------------------
        # Decision Mapping
        # -----------------------------

        decision_map = {

            0: "✅ Continue Monitoring",

            1: "⚠ Rest Recommended",

            2: "🏥 Seek Medical Attention",

            3: "🚨 Emergency Alert"
        }

        recommendation = decision_map[
            decision_prediction
        ]

        # -----------------------------
        # Alert Generation
        # -----------------------------

        if risk_probability > 0.85:

            create_alert(

                st.session_state.username,

                "Critical",

                "Critical cardiovascular risk detected."
            )

        elif risk_probability > 0.6:

            create_alert(

                st.session_state.username,

                "High",

                "Elevated cardiovascular risk detected."
            )

        # -----------------------------
        # Save Record
        # -----------------------------

        save_health_record(

            st.session_state.username,

            heart_rate,

            blood_pressure,

            cholesterol,

            risk_probability,

            recommendation
        )

        st.divider()

        # -----------------------------
        # Results Header
        # -----------------------------

        st.markdown(
            "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>📊 AI Health Analysis Results</p>",
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Risk Probability",
                f"{risk_probability:.2f}"
            )

        with col2:

            if risk_probability > 0.8:

                health_status = "🔴 Critical"

            elif risk_probability > 0.6:

                health_status = "🟠 High"

            elif risk_probability > 0.3:

                health_status = "🟡 Moderate"

            else:

                health_status = "🟢 Stable"

            st.metric(
                "Health Status",
                health_status
            )

        # -----------------------------
        # Recommendation Banner
        # -----------------------------

        st.markdown(
            "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin: 16px 0 8px 0;'>🤖 AI Recommendation</p>",
            unsafe_allow_html=True
        )

        if risk_probability > 0.8:

            st.error(f"**{recommendation}**")

        elif risk_probability > 0.6:

            st.warning(f"**{recommendation}**")

        else:

            st.success(f"**{recommendation}**")

        # -----------------------------
        # Health Insights Card
        # -----------------------------

        st.markdown(
            "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin: 16px 0 8px 0;'>📌 Health Insights</p>",
            unsafe_allow_html=True
        )

        with st.container(border=True):

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                st.metric("❤️ Heart Rate", f"{heart_rate} bpm")

            with c2:
                st.metric("🩸 Blood Pressure", f"{blood_pressure} mmHg")

            with c3:
                st.metric("🥗 Cholesterol", f"{cholesterol} mg/dL")

            with c4:
                st.metric("⚠️ AI Risk Score", f"{risk_probability:.2f}")