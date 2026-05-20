import pandas as pd

def generate_risk_probabilities(
    model,
    X
):

    probabilities = model.predict_proba(X)

    risk_probabilities = probabilities[:, 1]

    return risk_probabilities