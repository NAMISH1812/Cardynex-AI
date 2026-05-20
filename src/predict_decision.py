import pandas as pd
import numpy as np

# -----------------------------
# Decision Mapping
# -----------------------------

decision_map = {

    0: "Continue Monitoring",

    1: "Rest Recommended",

    2: "Seek Medical Attention",

    3: "Emergency Alert"
}


def predict_decision(
    hazard_model,
    decision_model,
    wearable_data
):

    # -----------------------------
    # Step 1: Hazard Prediction
    # -----------------------------

    risk_probability = (
        hazard_model
        .predict_proba(wearable_data)[0][1]
    )

    print(
        f"\nRisk Probability: "
        f"{risk_probability:.2f}"
    )

    # -----------------------------
    # Step 2: Build Decision Input
    # -----------------------------

    decision_input = pd.DataFrame({

        'heart_rate': [
            wearable_data[0][4]
        ],

        'blood_pressure': [
            wearable_data[0][2]
        ],

        'cholesterol': [
            wearable_data[0][3]
        ],

        'risk_probability': [
            risk_probability
        ]
    })

    # -----------------------------
    # Step 3: Decision Prediction
    # -----------------------------

    decision_prediction = (
        decision_model.predict(
            decision_input
        )[0]
    )

    # -----------------------------
    # Step 4: Convert to Text
    # -----------------------------

    recommendation = decision_map[
        decision_prediction
    ]

    print(
        f"\nRecommended Action:"
        f"\n{recommendation}"
    )