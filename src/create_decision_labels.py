def generate_decision_labels(
    risk_probabilities
):

    decision_labels = []

    for risk in risk_probabilities:

        if risk < 0.30:

            decision_labels.append(0)

        elif risk < 0.60:

            decision_labels.append(1)

        elif risk < 0.80:

            decision_labels.append(2)

        else:

            decision_labels.append(3)

    return decision_labels