import streamlit as st
import pandas as pd

from src.profile_manager import (
    load_user_records
)

from src.chatbot_engine import (
    generate_health_response
)

# -----------------------------
# AI Health Chatbot Page
# -----------------------------

def show_health_chatbot():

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
            '>🤖 AI Virtual Health Assistant</h1>
            <p style='margin:0; color:#9CA3AF; font-size:15px;'>
                Personalized AI-powered healthcare guidance based on your cardiovascular health analytics.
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
                <div style='font-size:40px; margin-bottom:12px;'>🩺</div>
                <div style='font-size:18px; font-weight:600; color:#FBBF24;'>No Health Records Found</div>
                <div style='font-size:14px; color:#6B7280; margin-top:6px;'>
                    Complete a Health Checkup first to enable AI assistant context.
                </div>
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
    # Latest Health Record
    # -----------------------------

    latest_record = df.iloc[-1]

    risk_probability = latest_record[
        'Risk Probability'
    ]

    # -----------------------------
    # Risk Level
    # -----------------------------

    if risk_probability > 0.8:

        risk_level = "High Risk"

    elif risk_probability > 0.5:

        risk_level = "Moderate Risk"

    else:

        risk_level = "Low Risk"

    # -----------------------------
    # User Context
    # -----------------------------

    user_data = f"""

    User Health Metrics:

    Heart Rate:
    {latest_record['Heart Rate']}

    Blood Pressure:
    {latest_record['Blood Pressure']}

    Cholesterol:
    {latest_record['Cholesterol']}

    Risk Probability:
    {latest_record['Risk Probability']}

    Risk Level:
    {risk_level}

    Recommendation:
    {latest_record['Recommendation']}
    """

    # -----------------------------
    # Health Snapshot
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>📌 Current Health Snapshot</p>",
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "❤️ Heart Rate",
            latest_record['Heart Rate']
        )

    with col2:

        st.metric(
            "🩸 Blood Pressure",
            latest_record['Blood Pressure']
        )

    with col3:

        st.metric(
            "⚠️ Risk Score",
            round(latest_record['Risk Probability'], 2)
        )

    with col4:

        risk_badge = (
            "🔴 High" if risk_probability > 0.8
            else "🟠 Moderate" if risk_probability > 0.5
            else "🟢 Low"
        )

        st.metric(
            "Risk Level",
            risk_badge
        )

    # -----------------------------
    # Health Status Banner
    # -----------------------------

    if risk_probability > 0.8:

        st.error(
            "🚨 **High cardiovascular risk detected.** Please consult a medical professional."
        )

    elif risk_probability > 0.5:

        st.warning(
            "⚠️ **Moderate cardiovascular risk detected.** Monitor your health closely."
        )

    else:

        st.success(
            "✅ **Cardiovascular indicators appear stable.** Keep up the healthy habits!"
        )

    st.divider()

    # -----------------------------
    # Quick Questions
    # -----------------------------

    st.markdown(
        "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;'>⚡ Quick Questions</p>",
        unsafe_allow_html=True
    )

    quick_prompt = None

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        if st.button(
            "🥗 Diet Tips",
            use_container_width=True
        ):

            quick_prompt = (
                "How can I improve my diet?"
            )

    with col2:

        if st.button(
            "🏃 Safe Exercises",
            use_container_width=True
        ):

            quick_prompt = (
                "What exercises are safe for me?"
            )

    with col3:

        if st.button(
            "❤️ Heart Health",
            use_container_width=True
        ):

            quick_prompt = (
                "How can I improve my heart health?"
            )

    with col4:

        if st.button(
            "😴 Lifestyle Tips",
            use_container_width=True
        ):

            quick_prompt = (
                "What lifestyle improvements do you recommend?"
            )

    st.divider()

    # -----------------------------
    # Chat Memory
    # -----------------------------

    chat_key = (
        f"chat_"
        f"{st.session_state.username}"
    )

    if chat_key not in st.session_state:

        st.session_state[
            chat_key
        ] = []

    # -----------------------------
    # Chat Header Row
    # -----------------------------

    col_title, col_clear = st.columns([5, 1])

    with col_title:

        st.markdown(
            "<p style='font-size:13px; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px;'>💬 Conversation</p>",
            unsafe_allow_html=True
        )

    with col_clear:

        if st.button(
            "🗑 Clear",
            use_container_width=True
        ):

            st.session_state[chat_key] = []

            st.rerun()

    # -----------------------------
    # Display Chat History
    # -----------------------------

    for message in st.session_state[
        chat_key
    ]:

        with st.chat_message(

            message["role"],

            avatar=(
                "👤"
                if message["role"] == "user"
                else "🩺"
            )
        ):

            st.markdown(
                message["content"]
            )

    # -----------------------------
    # Chat Input
    # -----------------------------

    user_prompt = st.chat_input(
        "Ask your AI health assistant..."
    )

    # -----------------------------
    # Final Prompt
    # -----------------------------

    prompt = None

    if quick_prompt:

        prompt = quick_prompt

    elif user_prompt:

        prompt = user_prompt

    # -----------------------------
    # Process Prompt
    # -----------------------------

    if prompt:

        # Store User Message

        st.session_state[
            chat_key
        ].append({

            "role": "user",

            "content": prompt
        })

        # Display User Message

        with st.chat_message(

            "user",

            avatar="👤"
        ):

            st.markdown(prompt)

        # Generate AI Response

        with st.chat_message(

            "assistant",

            avatar="🩺"
        ):

            with st.spinner(
                "🧠 Analyzing your health profile..."
            ):

                response = generate_health_response(

                    user_data,

                    prompt
                )

                st.markdown(response)

        # Store Assistant Response

        st.session_state[
            chat_key
        ].append({

            "role": "assistant",

            "content": response
        })