from src.preprocess import preprocess_data
import numpy as np
from src.train_models import (
    train_logistic_regression,
    train_random_forest,
    train_xgboost
)

from src.evaluate_models import (
    evaluate_model,
    create_comparison_table
)
from src.feature_importance import plot_feature_importance
from src.roc_analysis import plot_roc_curves
from src.save_model import save_model
from src.generate_risk_probabilities import (
    generate_risk_probabilities
)
from src.create_decision_labels import (
    generate_decision_labels
)
from src.create_decision_dataset import (
    create_decision_dataset
)
from src.train_decision_model import (
    train_decision_model
)
from src.predict_decision import (
    predict_decision
)
from src.simulate_wearable import (
    simulate_wearable_stream
)
# -----------------------------
# Preprocess Data
# -----------------------------

(
    X_train,
    X_test,
    y_train,
    y_test,
    feature_names,
    X_test_original
) = preprocess_data()

# -----------------------------
# Train Models
# -----------------------------

lr_model = train_logistic_regression(X_train, y_train)

rf_model = train_random_forest(X_train, y_train)


xgb_model = train_xgboost(X_train, y_train)

# -----------------------------
# Evaluate Models
# -----------------------------

lr_results = evaluate_model(
    lr_model,
    X_test,
    y_test
)

rf_results = evaluate_model(
    rf_model,
    X_test,
    y_test
)
risk_probabilities = generate_risk_probabilities(
    rf_model,
    X_test
)

print("\nRisk Probabilities:\n")

print(risk_probabilities[:10])

xgb_results = evaluate_model(
    xgb_model,
    X_test,
    y_test
)

# -----------------------------
# Comparison Table
# -----------------------------

results = [
    {
        'Model': 'Logistic Regression',
        **lr_results
    },

    {
        'Model': 'Random Forest',
        **rf_results
    },

    {
        'Model': 'XGBoost',
        **xgb_results
    }
]

comparison_table = create_comparison_table(results)

print("\nModel Comparison Table:\n")

print(comparison_table)
plot_feature_importance(
    rf_model,
    feature_names
)
plot_roc_curves(
    lr_model,
    rf_model,
    xgb_model,
    X_test,
    y_test
)
# -----------------------------
# Save Best Model
# -----------------------------

save_model(
    rf_model,
    "models/random_forest.pkl"
)
decision_labels = generate_decision_labels(
    risk_probabilities
)

print(decision_labels[:10])
decision_features = create_decision_dataset(
    X_test_original,
    risk_probabilities
)
print("\nDecision Dataset Sample:\n")
print(decision_features.head())
# -----------------------------
# Train Decision Model
# -----------------------------

decision_model = train_decision_model(
    decision_features,
    decision_labels
)
save_model(
    decision_model,
    "models/decision_random_forest.pkl"
)

print("\nDecision Model Trained Successfully!")
# -----------------------------
# Simulated Wearable Data
# -----------------------------
# age
# sex
# blood_pressure
# cholesterol
# heart_rate
# exang
# oldpeak

wearable_data = np.array([
    [55, 1, 150, 260, 145, 1, 2.5]
])
# -----------------------------
# Predict Hazard + Decision
# -----------------------------

# -----------------------------
# Real-Time Wearable Simulation
# -----------------------------

simulate_wearable_stream(
    rf_model,
    decision_model
)