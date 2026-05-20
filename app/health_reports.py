import streamlit as st
import pandas as pd
import plotly.express as px

from src.profile_manager import (
    load_user_records
)

# -----------------------------
# Health Reports Page
# -----------------------------

def show_health_reports():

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
            '>📊 Health Analytics Dashboard</h1>
            <p style='margin:0; color:#9CA3AF; font-size:15px;'>
                AI-powered cardiovascular analytics and healthcare trend visualization.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # -----------------------------
    # Load User Records
    # -----------------------------

    records = load_user_records(
        st.session_state.username
    )

    # -----------------------------
    # No Records
    # -----------------------------

    if len(records) == 0:

        st.markdown(
            """
            <div style='
                text-align:center;
                padding: 48px 24px;
                background: rgba(251,191,36,0.06);
                border: 1px solid rgba(251,191,36,0.2);
                border-radius: 12px;
                margin-top: 16px;
            '>
                <div style='font-size:40px; margin-bottom:12px;'>📋</div>
                <div style='font-size:18px; font-weight:600; color:#FBBF24;'>No Records Yet</div>
                <div style='font-size:14px; color:#6B7280; margin-top:6px;'>Complete a Health Checkup to generate your first report.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        return

    # -----------------------------
    # Create DataFrame
    # -----------------------------

    df = pd.DataFrame(

        records,

        columns=[

            "ID",
            "Username",
            "Timestamp",
            "Heart Rate",
            "Blood Pressure",
            "Cholesterol",
            "Risk Probability",
            "Recommendation"
        ]
    )

    # -----------------------------
    # Timestamp Conversion
    # -----------------------------

    df['Timestamp'] = pd.to_datetime(
        df['Timestamp']
    )

    # -----------------------------
    # Risk Level Classification
    # -----------------------------

    def classify_risk(risk):

        if risk > 0.8:

            return "High Risk"

        elif risk > 0.5:

            return "Moderate Risk"

        else:

            return "Low Risk"

    df['Risk Level'] = df[
        'Risk Probability'
    ].apply(classify_risk)

    # -----------------------------
    # Dashboard Metrics
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>⚙ Analytics Overview</p>",
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    critical_events = len(
        df[df['Risk Probability'] > 0.85]
    )

    with col1:

        st.metric(
            "Total Records",
            len(df)
        )

    with col2:

        st.metric(
            "Average Risk",
            round(df['Risk Probability'].mean(), 2)
        )

    with col3:

        st.metric(
            "Max Heart Rate",
            int(df['Heart Rate'].max())
        )

    with col4:

        st.metric(
            "🔴 Critical Events",
            critical_events
        )

    st.divider()

    # -----------------------------
    # Latest Health Status Banner
    # -----------------------------

    latest_record = df.iloc[-1]

    risk_probability = latest_record['Risk Probability']

    recommendation = latest_record['Recommendation']

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>🩺 Latest Health Assessment</p>",
        unsafe_allow_html=True
    )

    if risk_probability > 0.8:

        st.error(
            f"🚨 **High cardiovascular risk detected.** — Recommendation: {recommendation}"
        )

    elif risk_probability > 0.5:

        st.warning(
            f"⚠️ **Moderate cardiovascular risk detected.** — Recommendation: {recommendation}"
        )

    else:

        st.success(
            f"✅ **Cardiovascular indicators currently appear stable.** — Recommendation: {recommendation}"
        )

    st.divider()

    # -----------------------------
    # Health Records Table
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>🗂 Health Records</p>",
        unsafe_allow_html=True
    )

    st.dataframe(
        df,
        use_container_width=True
    )

    st.divider()

    # -----------------------------
    # Trend Charts — Row 1
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>📈 Vital Trends</p>",
        unsafe_allow_html=True
    )

    col_l, col_r = st.columns(2)

    with col_l:

        fig = px.line(
            df,
            x="Timestamp",
            y="Risk Probability",
            title="Cardiovascular Risk Trend",
            markers=True
        )

        fig.update_layout(
            margin=dict(t=40, b=20),
            title_font_size=14
        )

        st.plotly_chart(fig, use_container_width=True)

    with col_r:

        fig = px.area(
            df,
            x="Timestamp",
            y="Heart Rate",
            title="Heart Rate Monitoring"
        )

        fig.update_layout(
            margin=dict(t=40, b=20),
            title_font_size=14
        )

        st.plotly_chart(fig, use_container_width=True)

    # -----------------------------
    # Trend Charts — Row 2
    # -----------------------------

    col_l2, col_r2 = st.columns(2)

    with col_l2:

        fig = px.line(
            df,
            x="Timestamp",
            y="Blood Pressure",
            title="Blood Pressure Monitoring",
            markers=True
        )

        fig.update_layout(
            margin=dict(t=40, b=20),
            title_font_size=14
        )

        st.plotly_chart(fig, use_container_width=True)

    with col_r2:

        fig = px.bar(
            df,
            x="Timestamp",
            y="Cholesterol",
            title="Cholesterol Monitoring"
        )

        fig.update_layout(
            margin=dict(t=40, b=20),
            title_font_size=14
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -----------------------------
    # Distribution Charts — Row 3
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>📊 Distribution Analysis</p>",
        unsafe_allow_html=True
    )

    col_l3, col_r3 = st.columns(2)

    with col_l3:

        risk_counts = df['Risk Level'].value_counts()

        fig = px.pie(
            values=risk_counts.values,
            names=risk_counts.index,
            title="Risk Category Distribution"
        )

        fig.update_layout(
            margin=dict(t=40, b=20),
            title_font_size=14
        )

        st.plotly_chart(fig, use_container_width=True)

    with col_r3:

        recommendation_counts = df['Recommendation'].value_counts()

        fig = px.bar(
            x=recommendation_counts.index,
            y=recommendation_counts.values,
            title="AI Recommendation Distribution"
        )

        fig.update_layout(
            margin=dict(t=40, b=20),
            title_font_size=14,
            xaxis_tickangle=-20
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -----------------------------
    # Export
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>⬇ Export Health Report</p>",
        unsafe_allow_html=True
    )

    csv = df.to_csv(index=False)

    st.download_button(

        label="⬇  Download Health Report (CSV)",

        data=csv,

        file_name="health_report.csv",

        mime="text/csv",

        use_container_width=True,

        type="primary"
    )