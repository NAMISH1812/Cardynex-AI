import joblib

model = joblib.load(
    "../models/random_forest.pkl"
)

print("\nModel loaded successfully!")