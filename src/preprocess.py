import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data():

    # -----------------------------
    # Column Names
    # -----------------------------

    column_names = [
        'age',
        'sex',
        'cp',
        'trestbps',
        'chol',
        'fbs',
        'restecg',
        'thalach',
        'exang',
        'oldpeak',
        'slope',
        'ca',
        'thal',
        'num'
    ]

    # -----------------------------
    # Load Dataset
    # -----------------------------

    data = pd.read_csv(
        'dataset/processed.cleveland.data',
        names=column_names
    )

    # -----------------------------
    # Handle Missing Values
    # -----------------------------

    data = data.replace('?', np.nan)

    data = data.apply(pd.to_numeric)

    data = data.dropna()

    # -----------------------------
    # Convert Target to Binary
    # 0 = No Disease
    # 1 = Disease
    # -----------------------------

    data['num'] = data['num'].apply(
        lambda x: 0 if x == 0 else 1
    )

    # -----------------------------
    # Select Features
    # -----------------------------

    X = data[
        [
            'age',
            'sex',
            'trestbps',
            'chol',
            'thalach',
            'exang',
            'oldpeak'
        ]
    ]

    y = data['num']

    # -----------------------------
    # Preserve Original Data
    # -----------------------------

    X_original = X.copy()

    # -----------------------------
    # Train-Test Split
    # -----------------------------

    (
        X_train_original,
        X_test_original,
        y_train,
        y_test
    ) = train_test_split(
        X_original,
        y,
        test_size=0.2,
        random_state=42
    )

    # -----------------------------
    # Feature Scaling
    # -----------------------------

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X_train_original
    )

    X_test = scaler.transform(
        X_test_original
    )

    # -----------------------------
    # Return Processed Data
    # -----------------------------

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        X.columns,
        X_test_original
    )