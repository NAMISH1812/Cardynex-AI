import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score
)

def plot_roc_curves(
    lr_model,
    rf_model,
    xgb_model,
    X_test,
    y_test
):

    # -----------------------------
    # Get Probabilities
    # -----------------------------

    lr_probs = lr_model.predict_proba(X_test)[:, 1]

    rf_probs = rf_model.predict_proba(X_test)[:, 1]

    xgb_probs = xgb_model.predict_proba(X_test)[:, 1]

    # -----------------------------
    # ROC Curves
    # -----------------------------

    lr_fpr, lr_tpr, _ = roc_curve(
        y_test,
        lr_probs
    )

    rf_fpr, rf_tpr, _ = roc_curve(
        y_test,
        rf_probs
    )

    xgb_fpr, xgb_tpr, _ = roc_curve(
        y_test,
        xgb_probs
    )

    # -----------------------------
    # AUC Scores
    # -----------------------------

    lr_auc = roc_auc_score(
        y_test,
        lr_probs
    )

    rf_auc = roc_auc_score(
        y_test,
        rf_probs
    )

    xgb_auc = roc_auc_score(
        y_test,
        xgb_probs
    )

    # -----------------------------
    # Plot ROC Curves
    # -----------------------------

    plt.figure(figsize=(8, 6))

    plt.plot(
        lr_fpr,
        lr_tpr,
        label=f'Logistic Regression (AUC = {lr_auc:.2f})'
    )

    plt.plot(
        rf_fpr,
        rf_tpr,
        label=f'Random Forest (AUC = {rf_auc:.2f})'
    )

    plt.plot(
        xgb_fpr,
        xgb_tpr,
        label=f'XGBoost (AUC = {xgb_auc:.2f})'
    )

    # Random guessing line
    plt.plot([0, 1], [0, 1], linestyle='--')

    # Labels
    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve Comparison")

    plt.legend()

    plt.grid(True)

    plt.show()

    # Print Scores
    print("\nAUC Scores:")

    print(f"Logistic Regression AUC: {lr_auc:.2f}")

    print(f"Random Forest AUC: {rf_auc:.2f}")

    print(f"XGBoost AUC: {xgb_auc:.2f}")