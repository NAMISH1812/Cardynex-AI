from src.database import (
    conn,
    cursor
)

from datetime import datetime

# -----------------------------
# Save Health Record
# -----------------------------

def save_health_record(

    username,

    heart_rate,

    blood_pressure,

    cholesterol,

    risk_probability,

    recommendation
):

    cursor.execute(

        """
        INSERT INTO health_records (

            username,
            timestamp,
            heart_rate,
            blood_pressure,
            cholesterol,
            risk_probability,
            recommendation

        )

        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,

        (
            username,
            str(datetime.now()),
            heart_rate,
            blood_pressure,
            cholesterol,
            risk_probability,
            recommendation
        )
    )

    conn.commit()

# -----------------------------
# Load User Records
# -----------------------------

def load_user_records(
    username
):

    cursor.execute(

        """
        SELECT *

        FROM health_records

        WHERE username=?
        """,

        (username,)
    )

    rows = cursor.fetchall()

    return rows