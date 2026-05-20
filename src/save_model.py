import joblib

def save_model(model, filepath):

    joblib.dump(model, filepath)

    print(f"\nModel saved at: {filepath}")