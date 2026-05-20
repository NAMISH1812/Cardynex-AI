import pandas as pd
import os
from datetime import datetime


def save_health_record(
    heart_rate,
    blood_pressure,
    cholesterol,
    risk_probability,
    recommendation
):

    file_path = "data/health_history.csv"

    # -----------------------------
    # Create Record
    # -----------------------------

    record = pd.DataFrame([{

        "timestamp":
            datetime.now(),

        "heart_rate":
            heart_rate,

        "blood_pressure":
            blood_pressure,

        "cholesterol":
            cholesterol,

        "risk_probability":
            risk_probability,

        "recommendation":
            recommendation
    }])

    # -----------------------------
    # Save CSV
    # -----------------------------

    if os.path.exists(file_path):

        existing_df = pd.read_csv(
            file_path
        )

        updated_df = pd.concat(
            [existing_df, record],
            ignore_index=True
        )

        updated_df.to_csv(
            file_path,
            index=False
        )

    else:

        record.to_csv(
            file_path,
            index=False
        )