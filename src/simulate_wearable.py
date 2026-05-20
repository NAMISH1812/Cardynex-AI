import numpy as np
import random
import time

from src.predict_decision import (
    predict_decision
)


def simulate_wearable_stream(
    hazard_model,
    decision_model
):

    while True:

        # -----------------------------
        # Simulated Wearable Data
        # -----------------------------

        age = random.randint(40, 70)

        sex = random.randint(0, 1)

        blood_pressure = random.randint(110, 180)

        cholesterol = random.randint(150, 320)

        heart_rate = random.randint(60, 180)

        exang = random.randint(0, 1)

        oldpeak = round(
            random.uniform(0.0, 4.0),
            1
        )

        wearable_data = np.array([
            [
                age,
                sex,
                blood_pressure,
                cholesterol,
                heart_rate,
                exang,
                oldpeak
            ]
        ])

        # -----------------------------
        # Display Incoming Data
        # -----------------------------

        print("\n==========================")

        print("Incoming Wearable Data:\n")

        print(f"Age: {age}")

        print(f"Sex: {sex}")

        print(
            f"Blood Pressure: "
            f"{blood_pressure}"
        )

        print(
            f"Cholesterol: "
            f"{cholesterol}"
        )

        print(
            f"Heart Rate: "
            f"{heart_rate}"
        )

        print(f"Exang: {exang}")

        print(f"Oldpeak: {oldpeak}")

        # -----------------------------
        # Predict Decision
        # -----------------------------

        predict_decision(
            hazard_model,
            decision_model,
            wearable_data
        )

        # -----------------------------
        # Wait Before Next Reading
        # -----------------------------

        time.sleep(5)