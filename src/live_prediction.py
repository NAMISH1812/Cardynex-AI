import random
import numpy as np
import pandas as pd

decision_map = {

    0: "Continue Monitoring",

    1: "Rest Recommended",

    2: "Seek Medical Attention",

    3: "Emergency Alert"
}


def generate_live_prediction(
    hazard_model,
    decision_model
):

    # -----------------------------
    # Simulate Wearable Data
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
    # Hazard Prediction
    # -----------------------------

    risk_probability = (
        hazard_model
        .predict_proba(wearable_data)[0][1]
    )

    # -----------------------------
    # Decision Input
    # -----------------------------

    decision_input = pd.DataFrame({

        'heart_rate': [heart_rate],

        'blood_pressure': [blood_pressure],

        'cholesterol': [cholesterol],

        'risk_probability': [
            risk_probability
        ]
    })

    # -----------------------------
    # Decision Prediction
    # -----------------------------

    decision_prediction = (
        decision_model.predict(
            decision_input
        )[0]
    )

    recommendation = decision_map[
        decision_prediction
    ]

    return {

        "heart_rate": heart_rate,

        "blood_pressure": blood_pressure,

        "cholesterol": cholesterol,

        "risk_probability": risk_probability,

        "recommendation": recommendation
    }