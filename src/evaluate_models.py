import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    confusion_matrix
)

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    recall = recall_score(y_test, predictions)

    f1 = f1_score(y_test, predictions)

    cm = confusion_matrix(y_test, predictions)

    false_negatives = cm[1][0]

    return {
        'accuracy': accuracy,
        'recall': recall,
        'f1': f1,
        'false_negatives': false_negatives
    }


def create_comparison_table(results):

    comparison_table = pd.DataFrame(results)

    comparison_table = comparison_table.round(2)

    return comparison_table