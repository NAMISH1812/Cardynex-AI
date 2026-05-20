import sys
import os

BASE_DIR = os.path.dirname(
    os.path.dirname(__file__)
)

sys.path.append(BASE_DIR)

import streamlit as st

from src.auth import (
    register_user,
    login_user
)

from app.live_monitoring import (
    show_live_monitoring
)

from app.health_checkup import (
    show_health_checkup
)

from app.health_reports import (
    show_health_reports
)

from app.wearable_upload import (
    show_wearable_upload
)

from app.alerts_center import (
    show_alert_center
)

from app.health_chatbot import (
    show_health_chatbot
)
from app.styles import (
    load_css
)

# -----------------------------
# Page Config
# -----------------------------

st.set_page_config(

    page_title="PulseGuard AI",

    page_icon="🩺",

    layout="wide"
)
st.markdown(

    load_css(),

    unsafe_allow_html=True
)
# -----------------------------
# Session State
# -----------------------------

if "authenticated" not in st.session_state:

    st.session_state.authenticated = False

if "username" not in st.session_state:

    st.session_state.username = ""

# -----------------------------
# LOGIN / REGISTER PAGE
# -----------------------------

if not st.session_state.authenticated:

    # -----------------------------
    # Hero Header
    # -----------------------------

    st.markdown(
        """
        <div style='text-align:center; padding: 48px 0 24px 0;'>
            <div style='
                display: inline-flex;
                align-items: center;
                gap: 14px;
                margin-bottom: 12px;
            '>
                <span style='font-size: 52px;'>🩺</span>
                <h1 style='
                    margin: 0;
                    font-size: 48px;
                    font-weight: 800;
                    letter-spacing: -1px;
                    background: linear-gradient(135deg, #00E5A8 0%, #00B4D8 100%);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                '>PulseGuard AI</h1>
            </div>
            <p style='
                font-size: 17px;
                color: #9CA3AF;
                margin: 0;
                letter-spacing: 0.5px;
            '>AI-Powered Cardiovascular Healthcare Platform</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -----------------------------
    # Stats Strip
    # -----------------------------

    st.markdown(
        """
        <div style='
            display: flex;
            justify-content: center;
            gap: 40px;
            padding: 16px 0 36px 0;
        '>
            <div style='text-align:center;'>
                <div style='font-size:22px; font-weight:700; color:#00E5A8;'>AI</div>
                <div style='font-size:12px; color:#6B7280;'>Risk Prediction</div>
            </div>
            <div style='width:1px; background:#374151;'></div>
            <div style='text-align:center;'>
                <div style='font-size:22px; font-weight:700; color:#00B4D8;'>Live</div>
                <div style='font-size:12px; color:#6B7280;'>Monitoring</div>
            </div>
            <div style='width:1px; background:#374151;'></div>
            <div style='text-align:center;'>
                <div style='font-size:22px; font-weight:700; color:#00E5A8;'>24/7</div>
                <div style='font-size:12px; color:#6B7280;'>Health Alerts</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -----------------------------
    # Auth Card
    # -----------------------------

    _, col_card, _ = st.columns([1, 1.4, 1])

    with col_card:

        with st.container(border=True):

            menu = st.selectbox(

                "Select Option",

                [
                    "Login",
                    "Register"
                ],
                label_visibility="collapsed"
            )

            st.markdown(
                f"""
                <h3 style='
                    margin: 4px 0 20px 0;
                    font-size: 20px;
                    font-weight: 700;
                    color: #F9FAFB;
                '>{"🔑 Welcome Back" if menu == "Login" else "📝 Create Account"}</h3>
                """,
                unsafe_allow_html=True
            )

            # -----------------------------
            # REGISTER
            # -----------------------------

            if menu == "Register":

                name = st.text_input(
                    "Full Name",
                    placeholder="Dr. Jane Smith"
                )

                email = st.text_input(
                    "Email",
                    placeholder="you@example.com"
                )

                username = st.text_input(
                    "Username",
                    placeholder="Choose a username"
                )

                password = st.text_input(

                    "Password",

                    type="password",

                    placeholder="Create a strong password"
                )

                st.markdown(
                    "<div style='height:4px'></div>",
                    unsafe_allow_html=True
                )

                if st.button(
                    "Create Account →",
                    use_container_width=True,
                    type="primary"
                ):

                    success = register_user(

                        username,

                        name,

                        email,

                        password
                    )

                    if success:

                        st.success(
                            "✅ Account created! Please log in."
                        )

                    else:

                        st.error(
                            "⚠️ Username already exists."
                        )

            # -----------------------------
            # LOGIN
            # -----------------------------

            elif menu == "Login":

                username = st.text_input(
                    "Username",
                    placeholder="Enter your username"
                )

                password = st.text_input(

                    "Password",

                    type="password",

                    placeholder="Enter your password"
                )

                st.markdown(
                    "<div style='height:4px'></div>",
                    unsafe_allow_html=True
                )

                if st.button(
                    "Sign In →",
                    use_container_width=True,
                    type="primary"
                ):

                    success = login_user(

                        username,

                        password
                    )

                    if success:

                        st.session_state.authenticated = True

                        st.session_state.username = username

                        st.success(
                            "✅ Login successful!"
                        )

                        st.rerun()

                    else:

                        st.error(
                            "⚠️ Invalid username or password."
                        )

# -----------------------------
# MAIN APPLICATION
# -----------------------------

else:

    # -----------------------------
    # Sidebar Branding
    # -----------------------------

    st.sidebar.markdown(
        """
        <div style='padding: 8px 0 4px 0;'>
            <div style='
                font-size: 22px;
                font-weight: 800;
                background: linear-gradient(135deg, #00E5A8, #00B4D8);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                letter-spacing: -0.5px;
            '>🩺 PulseGuard AI</div>
            <div style='font-size: 12px; color: #6B7280; margin-top: 2px;'>
                AI Healthcare Platform
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.sidebar.divider()

    st.sidebar.markdown(
        f"""
        <div style='
            background: rgba(0,229,168,0.08);
            border: 1px solid rgba(0,229,168,0.2);
            border-radius: 8px;
            padding: 10px 14px;
            margin-bottom: 8px;
        '>
            <div style='font-size:11px; color:#6B7280; text-transform:uppercase; letter-spacing:1px;'>Logged in as</div>
            <div style='font-size:15px; font-weight:600; color:#00E5A8; margin-top:2px;'>
                👤 {st.session_state.username}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -----------------------------
    # Navigation Menu
    # -----------------------------

    page = st.sidebar.radio(

        "Navigation",

        [

            "Home",

            "Live Monitoring",

            "Health Checkup",

            "Health Reports",

            "Wearable Upload",

            "Alert Center",

            "AI Health Assistant"
        ]
    )

    # -----------------------------
    # Logout Button
    # -----------------------------

    if st.sidebar.button(
        "⏻  Logout",
        use_container_width=True
    ):

        st.session_state.authenticated = False

        st.session_state.username = ""

        st.rerun()

    # -----------------------------
    # HOME PAGE
    # -----------------------------

    if page == "Home":

        st.markdown(
            """
            <div style='text-align:center; padding: 40px 0 8px 0;'>
                <h1 style='
                    font-size: 56px;
                    font-weight: 900;
                    letter-spacing: -2px;
                    margin: 0 0 12px 0;
                    background: linear-gradient(135deg, #00E5A8 0%, #00B4D8 60%, #7C3AED 100%);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                '>🩺 PulseGuard AI</h1>
                <p style='
                    font-size: 18px;
                    color: #00E5A8;
                    margin: 0;
                    font-weight: 500;
                    letter-spacing: 0.5px;
                '>AI-Powered Healthcare Intelligence</p>
                <p style='
                    font-size: 15px;
                    color: #9CA3AF;
                    margin: 12px auto 0 auto;
                    max-width: 560px;
                    line-height: 1.6;
                '>
                    Intelligent healthcare analytics for cardiovascular risk prediction,
                    monitoring, alerting, and personalized AI guidance.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.divider()

        # -----------------------------
        # Feature Cards
        # -----------------------------

        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                st.markdown(
                    """
                    <div style='padding: 4px 0;'>
                        <div style='font-size:28px; margin-bottom:8px;'>🧠</div>
                        <div style='font-size:17px; font-weight:700; color:#F9FAFB; margin-bottom:6px;'>
                            AI Risk Prediction
                        </div>
                        <div style='font-size:14px; color:#9CA3AF; line-height:1.6;'>
                            Predict cardiovascular health risks using
                            machine learning models.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        with col2:

            with st.container(border=True):

                st.markdown(
                    """
                    <div style='padding: 4px 0;'>
                        <div style='font-size:28px; margin-bottom:8px;'>🤖</div>
                        <div style='font-size:17px; font-weight:700; color:#F9FAFB; margin-bottom:6px;'>
                            AI Health Assistant
                        </div>
                        <div style='font-size:14px; color:#9CA3AF; line-height:1.6;'>
                            Personalized healthcare guidance powered by AI.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        col3, col4 = st.columns(2)

        with col3:

            with st.container(border=True):

                st.markdown(
                    """
                    <div style='padding: 4px 0;'>
                        <div style='font-size:28px; margin-bottom:8px;'>🚨</div>
                        <div style='font-size:17px; font-weight:700; color:#F9FAFB; margin-bottom:6px;'>
                            Alert Management
                        </div>
                        <div style='font-size:14px; color:#9CA3AF; line-height:1.6;'>
                            Intelligent risk alerts and anomaly detection.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        with col4:

            with st.container(border=True):

                st.markdown(
                    """
                    <div style='padding: 4px 0;'>
                        <div style='font-size:28px; margin-bottom:8px;'>📊</div>
                        <div style='font-size:17px; font-weight:700; color:#F9FAFB; margin-bottom:6px;'>
                            Health Analytics
                        </div>
                        <div style='font-size:14px; color:#9CA3AF; line-height:1.6;'>
                            Visual healthcare trends and historical analytics.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.divider()

        # -----------------------------
        # Platform Status
        # -----------------------------

        st.subheader(
            "⚙ Platform Status"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "AI Models",
                "2 Active"
            )

        with col2:

            st.metric(
                "Database",
                "Connected"
            )

        with col3:

            st.metric(
                "AI Assistant",
                "Online"
            )

        # -----------------------------
        # Overview
        # -----------------------------

        st.subheader(
            "📌 System Overview"
        )

        st.info(
            """
            PulseGuard AI combines
            machine learning and
            AI-driven healthcare
            analytics to monitor
            cardiovascular health risks.

            The platform provides:

            • AI risk prediction
            • Health recommendations
            • Alert management
            • Health analytics
            • AI healthcare assistance
            """
        )

    # -----------------------------
    # LIVE MONITORING
    # -----------------------------

    elif page == "Live Monitoring":

        show_live_monitoring()

    # -----------------------------
    # HEALTH CHECKUP
    # -----------------------------

    elif page == "Health Checkup":

        show_health_checkup()

    # -----------------------------
    # HEALTH REPORTS
    # -----------------------------

    elif page == "Health Reports":

        show_health_reports()

    # -----------------------------
    # WEARABLE UPLOAD
    # -----------------------------

    elif page == "Wearable Upload":

        show_wearable_upload()

    # -----------------------------
    # ALERT CENTER
    # -----------------------------

    elif page == "Alert Center":

        show_alert_center()

    # -----------------------------
    # AI HEALTH ASSISTANT
    # -----------------------------

    elif page == "AI Health Assistant":

        show_health_chatbot()

st.divider()

st.caption(
    """
    PulseGuard AI © 2025

    AI-powered cardiovascular
    healthcare analytics platform.
    """
)