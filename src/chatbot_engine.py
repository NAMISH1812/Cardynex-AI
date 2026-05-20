from dotenv import load_dotenv

import os
import re
import requests

# -----------------------------
# Load Environment Variables
# -----------------------------

load_dotenv()

API_KEY = os.getenv(
    "GROQ_API_KEY"
)

API_URL = os.getenv(
    "GROQ_API_URL"
)

# -----------------------------
# Strip Think Tags
# -----------------------------

def strip_think_tags(text):

    # Remove <think>...</think> blocks
    # including multiline content

    cleaned = re.sub(

        r"<think>.*?</think>",

        "",

        text,

        flags=re.DOTALL | re.IGNORECASE
    )

    # Also strip any orphaned opening
    # or closing think tags

    cleaned = re.sub(

        r"</?think>",

        "",

        cleaned,

        flags=re.IGNORECASE
    )

    return cleaned.strip()


# -----------------------------
# Generate Health Response
# -----------------------------

def generate_health_response(

    user_data,

    user_question
):

    # -----------------------------
    # System Prompt
    # -----------------------------

    system_prompt = f"""

    You are PulseGuard AI,
    an advanced healthcare assistant.

    Your responsibilities:

    - cardiovascular wellness guidance
    - personalized diet suggestions
    - exercise recommendations
    - stress management advice
    - healthy lifestyle improvements

    USER HEALTH DATA:

    {user_data}

    IMPORTANT RULES:

    - NEVER reveal internal reasoning
    - NEVER output chain-of-thought
    - NEVER use <think> tags
    - ONLY provide final answers
    - Keep responses professional
    - Do NOT diagnose diseases
    - Encourage medical consultation
      for serious conditions

    RESPONSE FORMAT:

    ## Health Assessment
    ## Diet Recommendations
    ## Exercise Suggestions
    ## Lifestyle Improvements
    ## Medical Advice
    """

    # -----------------------------
    # Headers
    # -----------------------------

    headers = {

        "Authorization":
            f"Bearer {API_KEY}",

        "Content-Type":
            "application/json"
    }

    # -----------------------------
    # Payload
    # -----------------------------

    payload = {

        "model":
            "llama-3.3-70b-versatile",

        "messages": [

            {
                "role": "system",

                "content":
                    system_prompt
            },

            {
                "role": "user",

                "content":
                    user_question
            }
        ],

        "temperature": 0.3,

        "max_tokens": 600
    }

    # -----------------------------
    # API Request
    # -----------------------------

    try:

        response = requests.post(

            API_URL,

            headers=headers,

            json=payload,

            timeout=60
        )

    except Exception as e:

        return f"""
        Connection Error:

        {e}
        """

    # -----------------------------
    # Error Check
    # -----------------------------

    if response.status_code != 200:

        return f"""
        API Request Failed

        Status Code:
        {response.status_code}

        Response:
        {response.text}
        """

    # -----------------------------
    # Parse Response
    # -----------------------------

    try:

        result = response.json()

        reply = result[
            'choices'
        ][0]['message']['content']

    except Exception as e:

        return f"""
        Response Parsing Error

        Error:
        {e}

        Response:
        {response.text}
        """

    # -----------------------------
    # Final Cleanup
    # -----------------------------

    # Strip any leaked <think> blocks
    # from reasoning models (e.g. Llama)

    cleaned_reply = strip_think_tags(
        str(reply)
    )

    # -----------------------------
    # Empty Response Check
    # -----------------------------

    if cleaned_reply == "":

        return """
        Unable to generate
        healthcare guidance.
        """

    return cleaned_reply