import os
import joblib
import numpy as np

# -----------------------------
# Load Model
# -----------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(__file__)
)

model_path = os.path.join(
    BASE_DIR,
    "models",
    "random_forest.pkl"
)

model = joblib.load(model_path)

# -----------------------------
# Simulated Wearable Input
# -----------------------------
# age
# sex
# trestbps
# chol
# thalach
# exang
# oldpeak

age = int(input("Enter Age: "))

sex = int(input("Enter Sex (1=Male, 0=Female): "))

bp = int(input("Enter Resting BP: "))

chol = int(input("Enter Cholesterol: "))

hr = int(input("Enter Heart Rate: "))

exang = int(input("Exercise Angina (1=Yes, 0=No): "))

oldpeak = float(input("Enter Oldpeak: "))

wearable_data = np.array([
    [age, sex, bp, chol, hr, exang, oldpeak]
])

# -----------------------------
# Predict
# -----------------------------

prediction = model.predict(
    wearable_data
)

probability = model.predict_proba(
    wearable_data
)

# -----------------------------
# Output
# -----------------------------

if prediction[0] == 1:

    print("\n Health Risk Detected")

else:

    print("\nNo Immediate Risk")

print(
    f"\nRisk Probability: "
    f"{probability[0][1]:.2f}"
)