from src.database import (
    conn,
    cursor
)

from datetime import datetime

# -----------------------------
# Create Alert
# -----------------------------

def create_alert(

    username,

    severity,

    message
):

    cursor.execute(

        """
        INSERT INTO alerts (

            username,
            timestamp,
            severity,
            message

        )

        VALUES (?, ?, ?, ?)
        """,

        (
            username,
            str(datetime.now()),
            severity,
            message
        )
    )

    conn.commit()

# -----------------------------
# Get User Alerts
# -----------------------------

def get_user_alerts(
    username
):

    cursor.execute(

        """
        SELECT *

        FROM alerts

        WHERE username=?

        ORDER BY id DESC
        """,

        (username,)
    )

    alerts = cursor.fetchall()

    return alerts