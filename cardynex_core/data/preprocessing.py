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


def preprocess_dataset(
    dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreprocessedDataset:
    """Load, select features, split, and scale the Cleveland dataset."""
    data = load_cleveland_dataset(dataset_path)
    feature_names = list(HAZARD_FEATURE_COLUMNS)

    X_original = data[feature_names].copy()
    y = data["num"].astype(int)

    X_train_original, X_test_original, y_train, y_test = train_test_split(
        X_original,
        y,
        test_size=test_size,
        random_state=random_state,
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
