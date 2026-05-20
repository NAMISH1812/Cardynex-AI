import sys
import os

BASE_DIR = os.path.dirname(
    os.path.dirname(__file__)
)

sys.path.append(BASE_DIR)

import streamlit as st
import joblib
import pandas as pd

from streamlit_autorefresh import (
    st_autorefresh
)

from src.live_prediction import (
    generate_live_prediction
)

# -----------------------------
# Live Monitoring Page
# -----------------------------

def show_live_monitoring():

    # -----------------------------
    # Auto Refresh
    # -----------------------------

    st_autorefresh(
        interval=5000,
        key="live_monitor"
    )

    # -----------------------------
    # Load Models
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
    # Generate AI Monitoring Results
    # -----------------------------

    results = generate_live_prediction(

        hazard_model,

        decision_model
    )

    # -----------------------------
    # Page Hero
    # -----------------------------

    st.markdown(
        """
        <div style='padding: 28px 0 8px 0; display:flex; align-items:center; justify-content:space-between;'>
            <div>
                <h1 style='margin: 0 0 6px 0; font-size: 36px; font-weight: 800; letter-spacing: -0.5px;'>
                    🧠 AI Live Monitoring
                </h1>
                <p style='margin:0; color:#9CA3AF; font-size:15px;'>
                    AI-simulated cardiovascular monitoring — refreshes every 5 seconds.
                </p>
            </div>
            <div style='
                background: rgba(0,229,168,0.1);
                border: 1px solid rgba(0,229,168,0.3);
                border-radius: 20px;
                padding: 6px 14px;
                font-size: 13px;
                font-weight: 600;
                color: #00E5A8;
            '>● LIVE</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # -----------------------------
    # Information Banner
    # -----------------------------

    st.info(
        "This module demonstrates AI-driven cardiovascular risk monitoring using simulated wearable-inspired health metrics.",
        icon="ℹ️"
    )

    # -----------------------------
    # Simulated Metrics
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin: 16px 0 12px 0;'>📊 Simulated Health Metrics</p>",
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "❤️ Heart Rate",
            f"{results['heart_rate']} bpm"
        )

    with col2:

        st.metric(
            "🩸 Blood Pressure",
            f"{results['blood_pressure']} mmHg"
        )

    with col3:

        st.metric(
            "⚠️ Risk Score",
            f"{results['risk_probability']:.2f}"
        )

    st.divider()

    # -----------------------------
    # AI Recommendation
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>🤖 AI Recommendation</p>",
        unsafe_allow_html=True
    )

    recommendation = results['recommendation']

    if results['risk_probability'] > 0.8:

        st.error(f"**{recommendation}**")

    elif results['risk_probability'] > 0.6:

        st.warning(f"**{recommendation}**")

    else:

        st.success(f"**{recommendation}**")

    # -----------------------------
    # AI Monitoring Insights
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin: 16px 0 8px 0;'>🧠 AI Monitoring Insights</p>",
        unsafe_allow_html=True
    )

    if results['risk_probability'] > 0.8:

        st.warning(
            "**Elevated cardiovascular risk pattern detected.** Continuous monitoring and medical consultation recommended."
        )

    elif results['risk_probability'] > 0.5:

        st.info(
            "**Moderate cardiovascular risk trend detected.** Lifestyle improvements may help reduce risk."
        )

    else:

        st.success(
            "**Cardiovascular indicators currently appear stable.**"
        )

    st.divider()

    # -----------------------------
    # Simulated Trend Analytics
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>📈 Simulated Vital Trends</p>",
        unsafe_allow_html=True
    )

    chart_data = pd.DataFrame({

        "Heart Rate": [
            results['heart_rate']
        ],

        "Blood Pressure": [
            results['blood_pressure']
        ],

        "Risk Probability": [
            results['risk_probability']
        ]
    })

    st.line_chart(chart_data)

    # -----------------------------
    # Emergency Alert
    # -----------------------------

    if results['risk_probability'] > 0.85:

        st.divider()

        st.error(
            "🚨 **CRITICAL RISK ALERT** — Critical cardiovascular anomaly pattern detected. Immediate medical attention recommended."
        )

    st.divider()

    # -----------------------------
    # System Pipeline
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>⚙ System Pipeline</p>",
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div style='
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            padding: 16px;
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 10px;
            font-size: 13px;
            color: #D1D5DB;
        '>
            <span style='background:rgba(0,229,168,0.12); color:#00E5A8; padding:4px 10px; border-radius:6px; font-weight:600;'>Simulated Metrics</span>
            <span style='color:#4B5563;'>→</span>
            <span style='background:rgba(0,180,216,0.12); color:#00B4D8; padding:4px 10px; border-radius:6px; font-weight:600;'>AI Risk Prediction</span>
            <span style='color:#4B5563;'>→</span>
            <span style='background:rgba(124,58,237,0.12); color:#A78BFA; padding:4px 10px; border-radius:6px; font-weight:600;'>Decision Intelligence</span>
            <span style='color:#4B5563;'>→</span>
            <span style='background:rgba(0,229,168,0.12); color:#00E5A8; padding:4px 10px; border-radius:6px; font-weight:600;'>Healthcare Recommendation</span>
            <span style='color:#4B5563;'>→</span>
            <span style='background:rgba(239,68,68,0.12); color:#F87171; padding:4px 10px; border-radius:6px; font-weight:600;'>Alert Detection</span>
        </div>
        """,
        unsafe_allow_html=True
    )