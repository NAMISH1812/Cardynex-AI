import streamlit as st
import pandas as pd

from src.alert_manager import (
    get_user_alerts
)

# -----------------------------
# Alert Center Page
# -----------------------------

def show_alert_center():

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
            '>🚨 Alert Center</h1>
            <p style='margin:0; color:#9CA3AF; font-size:15px;'>
                AI-generated healthcare alerts and cardiovascular risk warnings.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # -----------------------------
    # Load Alerts
    # -----------------------------

    alerts = get_user_alerts(
        st.session_state.username
    )

    # -----------------------------
    # No Alerts
    # -----------------------------

    if len(alerts) == 0:

        st.markdown(
            """
            <div style='
                text-align:center;
                padding: 48px 24px;
                background: rgba(0,229,168,0.06);
                border: 1px solid rgba(0,229,168,0.2);
                border-radius: 12px;
                margin-top: 16px;
            '>
                <div style='font-size:40px; margin-bottom:12px;'>✅</div>
                <div style='font-size:18px; font-weight:600; color:#00E5A8;'>All Clear</div>
                <div style='font-size:14px; color:#6B7280; margin-top:6px;'>No alerts on record for your account.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        return

    # -----------------------------
    # Create DataFrame
    # -----------------------------

    df = pd.DataFrame(

        alerts,

        columns=[

            "ID",
            "Username",
            "Timestamp",
            "Severity",
            "Message"
        ]
    )

    # -----------------------------
    # Alert Summary
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>📌 Alert Summary</p>",
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    critical_count = len(
        df[df['Severity'] == "Critical"]
    )

    high_count = len(
        df[df['Severity'] == "High"]
    )

    with col1:

        st.metric(
            "Total Alerts",
            len(df)
        )

    with col2:

        st.metric(
            "🔴 Critical",
            critical_count
        )

    with col3:

        st.metric(
            "🟠 High Risk",
            high_count
        )

    st.divider()

    # -----------------------------
    # Active Alerts
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>🚨 Active Alerts</p>",
        unsafe_allow_html=True
    )

    for _, row in df.iterrows():

        severity = row['Severity']

        message = row['Message']

        timestamp = row['Timestamp']

        if severity == "Critical":

            st.error(
                f"🚨 **CRITICAL** — {message}  \n`{timestamp}`"
            )

        elif severity == "High":

            st.warning(
                f"⚠️ **HIGH RISK** — {message}  \n`{timestamp}`"
            )

        else:

            st.info(
                f"ℹ️ **ALERT** — {message}  \n`{timestamp}`"
            )

    st.divider()

    # -----------------------------
    # Alert History
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>🗂 Alert History</p>",
        unsafe_allow_html=True
    )

    st.dataframe(
        df,
        use_container_width=True
    )

    st.divider()

    # -----------------------------
    # Charts Row
    # -----------------------------

    col_left, col_right = st.columns(2)

    with col_left:

        st.markdown(
            "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>📊 Severity Distribution</p>",
            unsafe_allow_html=True
        )

        severity_counts = df['Severity'].value_counts()

        st.bar_chart(severity_counts)

    with col_right:

        st.markdown(
            "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>📈 Alert Timeline</p>",
            unsafe_allow_html=True
        )

        timeline_df = df.copy()

        timeline_df['Timestamp'] = pd.to_datetime(
            timeline_df['Timestamp']
        )

        timeline_df = timeline_df.sort_values(
            by='Timestamp'
        )

        timeline_df['Alert Count'] = range(
            1,
            len(timeline_df) + 1
        )

        st.line_chart(
            timeline_df.set_index('Timestamp')['Alert Count']
        )

    st.divider()

    # -----------------------------
    # AI Safety Recommendations
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>🧠 AI Safety Recommendations</p>",
        unsafe_allow_html=True
    )

    if critical_count > 0:

        st.error(
            "**Multiple critical cardiovascular risk alerts detected.** Immediate medical consultation is strongly recommended."
        )

    elif high_count > 0:

        st.warning(
            "**Elevated cardiovascular health risks detected.** Lifestyle monitoring and medical evaluation recommended."
        )

    else:

        st.success(
            "**No major cardiovascular risks currently detected.** Continue regular monitoring."
        )

    st.divider()

    # -----------------------------
    # Export Alerts
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>⬇ Export Alerts</p>",
        unsafe_allow_html=True
    )

    csv = df.to_csv(index=False)

    st.download_button(

        label="⬇  Download Alert Report (CSV)",

        data=csv,

        file_name="alert_report.csv",

        mime="text/csv",

        use_container_width=True,

        type="primary"
    )