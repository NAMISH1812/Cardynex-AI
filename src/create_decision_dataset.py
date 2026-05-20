import pandas as pd

def create_decision_dataset(
    X_original,
    risk_probabilities
):

    decision_features = pd.DataFrame({

        'heart_rate':
            X_original['thalach'],

        'blood_pressure':
            X_original['trestbps'],

        'cholesterol':
            X_original['chol'],

        'risk_probability':
            risk_probabilities
    })

    return decision_features