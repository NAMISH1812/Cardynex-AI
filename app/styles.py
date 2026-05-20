def load_css():

    return """
    <style>

    /* Main Background */

    .stApp {

        background-color: #0E1117;
    }

    /* Sidebar */

    section[data-testid="stSidebar"] {

        background-color: #161B22;
    }

    /* Cards */

    div[data-testid="metric-container"] {

        background-color: #161B22;

        border: 1px solid #2A2F3A;

        padding: 15px;

        border-radius: 15px;

        box-shadow: 0px 4px 15px rgba(0,0,0,0.3);
    }

    /* Buttons */

    .stButton > button {

        width: 100%;

        border-radius: 12px;

        height: 3em;

        background-color: #00E5A8;

        color: black;

        font-weight: bold;

        border: none;
    }

    /* Chat Messages */

    .stChatMessage {

        border-radius: 15px;

        padding: 10px;
    }

    /* Headers */

    h1, h2, h3 {

        color: white;
    }

    /* DataFrames */

    .stDataFrame {

        border-radius: 15px;
    }

    </style>
    """