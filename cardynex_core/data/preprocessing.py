"""Dataset loading, cleaning, feature selection, and scaling for cardiovascular ML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from cardynex_core.config import (
    CLEVELAND_COLUMNS,
    CLINICAL_FEATURE_COLUMNS,
    DEFAULT_DATASET_PATH,
    HAZARD_FEATURE_COLUMNS,
)


@dataclass
class PreprocessedDataset:
    """Container for preprocessed training and evaluation datasets."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: pd.Series
    y_test: pd.Series
    feature_names: List[str]
    X_train_original: pd.DataFrame
    X_test_original: pd.DataFrame
    scaler: StandardScaler


def load_cleveland_dataset(
    dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
) -> pd.DataFrame:
    """Load and clean the UCI Cleveland Heart Disease dataset.

    Replaces '?' missing markers with NaN, converts all columns to numeric,
    drops incomplete rows, and binarizes the target column (`num`: 0 -> 0, >0 -> 1).
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    data = pd.read_csv(path, names=list(CLEVELAND_COLUMNS))
    data = data.replace("?", np.nan)
    data = data.apply(pd.to_numeric, errors="coerce")
    data = data.dropna().reset_index(drop=True)
    data["num"] = data["num"].apply(lambda x: 0 if x == 0 else 1)
    return data


def engineer_cardiovascular_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive domain-grounded cardiovascular features strictly from row-level vitals (zero leakage).

    Features added:
    - `hr_reserve_ratio`: heart rate relative to age-predicted max heart rate (220 - age)
    - `rate_pressure_product`: (thalach * trestbps) / 1000.0 (myocardial oxygen demand index)
    - `oldpeak_x_exang`: interaction between ST depression and exercise-induced angina
    - `age_x_oldpeak`: age-weighted ST depression interaction
    """
    enriched = df.copy()
    max_hr = np.maximum(220.0 - enriched["age"].astype(float), 1.0)
    enriched["hr_reserve_ratio"] = enriched["thalach"].astype(float) / max_hr
    enriched["rate_pressure_product"] = (
        enriched["thalach"].astype(float) * enriched["trestbps"].astype(float)
    ) / 1000.0
    enriched["oldpeak_x_exang"] = (
        enriched["oldpeak"].astype(float) * enriched["exang"].astype(float)
    )
    enriched["age_x_oldpeak"] = (
        enriched["age"].astype(float) * enriched["oldpeak"].astype(float)
    )
    return enriched


def preprocess_dataset(
    dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    feature_set: str = "wearable",
    include_engineered_features: bool = False,
) -> PreprocessedDataset:
    """Load, select features, optionally engineer domain features, split, and scale."""
    data = load_cleveland_dataset(dataset_path)
    if feature_set == "wearable":
        base_cols = list(HAZARD_FEATURE_COLUMNS)
    elif feature_set == "clinical":
        base_cols = list(CLINICAL_FEATURE_COLUMNS)
    else:
        raise ValueError(f"Unsupported feature_set '{feature_set}'. Use 'wearable' or 'clinical'.")

    X_original = data[base_cols].copy()
    if include_engineered_features:
        X_original = engineer_cardiovascular_features(X_original)
    feature_names = list(X_original.columns)
    y = data["num"].astype(int)

    X_train_original, X_test_original, y_train, y_test = train_test_split(
        X_original,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_original)
    X_test = scaler.transform(X_test_original)

    return PreprocessedDataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_names,
        X_train_original=X_train_original,
        X_test_original=X_test_original,
        scaler=scaler,
    )
