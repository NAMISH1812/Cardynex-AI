import sys
import os

BASE_DIR = os.path.dirname(
    os.path.dirname(__file__)
)

sys.path.append(BASE_DIR)

import streamlit as st
import pandas as pd
import numpy as np
import joblib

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
# Decision Mapping
# -----------------------------

decision_map = {

    0: "✅ Continue Monitoring",

    1: "⚠ Rest Recommended",

    2: "🏥 Seek Medical Attention",

    3: "🚨 Emergency Alert"
}

# -----------------------------
# Wearable Upload Page
# -----------------------------

def show_wearable_upload():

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
            '>⌚ Wearable Data Upload</h1>
            <p style='margin:0; color:#9CA3AF; font-size:15px;'>
                Upload smartwatch or wearable CSV data for AI-powered healthcare analysis.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # -----------------------------
    # Required Columns Info
    # -----------------------------

    with st.expander("📋 Required CSV Columns", expanded=False):

        st.markdown(
            """
            Your CSV must include these columns:

            | Column | Description |
            |---|---|
            | `age` | Patient age |
            | `sex` | Sex (0 = Female, 1 = Male) |
            | `trestbps` | Resting blood pressure |
            | `chol` | Cholesterol level |
            | `thalach` | Max heart rate |
            | `exang` | Exercise-induced angina (0/1) |
            | `oldpeak` | ST depression (oldpeak) |
            """,
            unsafe_allow_html=False
        )

    # -----------------------------
    # Upload CSV
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin: 16px 0 8px 0;'>📁 Upload File</p>",
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload Wearable CSV File",
        type=["csv"],
        label_visibility="collapsed"
    )

    # -----------------------------
    # Process File
    # -----------------------------

    if uploaded_file is not None:

        try:

            df = pd.read_csv(
                uploaded_file
            )

        except Exception as e:

            st.error(
                f"⚠️ Error reading CSV: {e}"
            )

            return

        # -----------------------------
        # Preview Data
        # -----------------------------

        st.markdown(
            "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin: 16px 0 8px 0;'>📄 Data Preview</p>",
            unsafe_allow_html=True
        )

        st.dataframe(
            df.head(),
            use_container_width=True
        )

        # -----------------------------
        # Required Columns
        # -----------------------------

        required_columns = [

            'age',
            'sex',
            'trestbps',
            'chol',
            'thalach',
            'exang',
            'oldpeak'
        ]

        missing_columns = [

            col for col in required_columns
            if col not in df.columns
        ]

        # -----------------------------
        # Missing Column Check
        # -----------------------------

        if len(missing_columns) > 0:

            st.error(
                f"⚠️ Missing required columns: `{'`, `'.join(missing_columns)}`"
            )

            return

        # -----------------------------
        # Convert Numeric Columns
        # -----------------------------

        for col in required_columns:

            df[col] = pd.to_numeric(
                df[col],
                errors='coerce'
            )

        # -----------------------------
        # Remove Invalid Rows
        # -----------------------------

        df = df.dropna()

        if len(df) == 0:

            st.error(
                "⚠️ No valid rows remaining after cleaning."
            )

            return

        # -----------------------------
        # Hazard Prediction
        # -----------------------------

        X = df[required_columns]

        risk_probabilities = (
            hazard_model
            .predict_proba(X)[:, 1]
        )

        df['risk_probability'] = (
            risk_probabilities
        )

        # -----------------------------
        # Decision Model Features
        # -----------------------------

        decision_features = pd.DataFrame({

            'heart_rate':
                df['thalach'],

            'blood_pressure':
                df['trestbps'],

            'cholesterol':
                df['chol'],

            'risk_probability':
                risk_probabilities
        })

        # -----------------------------
        # Decision Predictions
        # -----------------------------

        decision_predictions = (
            decision_model.predict(
                decision_features
            )
        )

        df['recommendation'] = [

            decision_map[p]
            for p in decision_predictions
        ]

        st.divider()

        # -----------------------------
        # Summary Metrics
        # -----------------------------

        st.markdown(
            "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>📌 Analysis Summary</p>",
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        avg_risk = round(
            df['risk_probability'].mean(),
            2
        )

        critical_events = len(
            df[df['risk_probability'] > 0.85]
        )

        with col1:

            st.metric(
                "Total Records",
                len(df)
            )

        with col2:

            st.metric(
                "Average Risk Score",
                avg_risk
            )

        with col3:

            st.metric(
                "🔴 Critical Alerts",
                critical_events
            )

        st.divider()

        # -----------------------------
        # Results Table
        # -----------------------------

        st.markdown(
            "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>📊 AI Analysis Results</p>",
            unsafe_allow_html=True
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        st.divider()

        # -----------------------------
        # Trend Charts
        # -----------------------------

        st.markdown(
            "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>📈 Vital Trends</p>",
            unsafe_allow_html=True
        )

        col_l, col_r = st.columns(2)

        with col_l:

            st.markdown(
                "<p style='font-size:12px; color:#9CA3AF; margin-bottom:4px;'>Risk Probability</p>",
                unsafe_allow_html=True
            )

            st.line_chart(
                df['risk_probability']
            )

        with col_r:

            st.markdown(
                "<p style='font-size:12px; color:#9CA3AF; margin-bottom:4px;'>Heart Rate</p>",
                unsafe_allow_html=True
            )

            st.line_chart(
                df['thalach']
            )

        st.markdown(
            "<p style='font-size:12px; color:#9CA3AF; margin-bottom:4px;'>Blood Pressure</p>",
            unsafe_allow_html=True
        )

        st.line_chart(
            df['trestbps']
        )

        st.divider()

        # -----------------------------
        # Critical Alerts
        # -----------------------------

        high_risk_df = df[
            df['risk_probability'] > 0.85
        ]

        st.markdown(
            "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>🚨 Critical Alerts</p>",
            unsafe_allow_html=True
        )

        if len(high_risk_df) > 0:

            st.error(
                f"**{len(high_risk_df)} critical health event(s) detected.** Review records below."
            )

            st.dataframe(
                high_risk_df,
                use_container_width=True
            )

        else:

            st.success(
                "✅ **No critical events detected** across all uploaded records."
            )

        st.divider()

        # -----------------------------
        # Download Results
        # -----------------------------

        st.markdown(
            "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>⬇ Export AI Analysis</p>",
            unsafe_allow_html=True
        )

        csv = df.to_csv(index=False)

        st.download_button(

            label="⬇  Download Analysis Report (CSV)",

            data=csv,

            file_name="wearable_analysis.csv",

            mime="text/csv",

            use_container_width=True,

            type="primary"
        )