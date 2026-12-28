"""Dataset loading, multi-cohort merging, cleaning, feature engineering, and leakage-free preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from cardynex_core.config import (
    CLEVELAND_COLUMNS,
    CLINICAL_FEATURE_COLUMNS,
    DEFAULT_CLEVELAND_DATASET_PATH,
    DEFAULT_COMBINED_DATASET_PATH,
    DEFAULT_DATASET_DIR,
    DEFAULT_DATASET_PATH,
    HAZARD_FEATURE_COLUMNS,
    UCI_COHORT_FILES,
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
    imputer: Optional[SimpleImputer] = None


def _clean_uci_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """Clean raw 14-column UCI Heart Disease data without imputing (prevents leakage)."""
    df = data.replace("?", np.nan)
    df = df.apply(pd.to_numeric, errors="coerce")
    # Treat physiologically impossible 0 values in resting BP and cholesterol as missing
    if "trestbps" in df.columns:
        df.loc[df["trestbps"] <= 0, "trestbps"] = np.nan
    if "chol" in df.columns:
        df.loc[df["chol"] <= 0, "chol"] = np.nan
    df = df.dropna(subset=["num"]).copy()
    df["num"] = df["num"].apply(lambda x: 0 if x == 0 else 1).astype(int)
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def build_combined_uci_dataset(
    dataset_dir: Union[str, Path] = DEFAULT_DATASET_DIR,
    output_path: Union[str, Path] = DEFAULT_COMBINED_DATASET_PATH,
    cohort_files: Sequence[str] = UCI_COHORT_FILES,
) -> pd.DataFrame:
    """Merge, clean, deduplicate, and persist all available UCI Heart Disease hospital cohorts."""
    base_dir = Path(dataset_dir)
    frames: List[pd.DataFrame] = []
    for filename in cohort_files:
        fpath = base_dir / filename
        if fpath.exists():
            raw = pd.read_csv(fpath, names=list(CLEVELAND_COLUMNS))
            frames.append(_clean_uci_dataframe(raw))

    if not frames:
        raise FileNotFoundError(f"No UCI cohort files found in {base_dir}")

    combined = pd.concat(frames, ignore_index=True).drop_duplicates().reset_index(drop=True)
    # Remove sparse records missing 4+ of the 7 core wearable vitals and deduplicate on core vitals
    wearable_cols = list(HAZARD_FEATURE_COLUMNS)
    valid_vital_counts = combined[wearable_cols].notna().sum(axis=1)
    combined = combined[valid_vital_counts >= 4].drop_duplicates(subset=wearable_cols).reset_index(drop=True)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out, index=False, header=False, na_rep="?")
    return combined


def load_cleveland_dataset(
    dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
    dropna: bool = False,
) -> pd.DataFrame:
    """Load and clean the UCI Heart Disease dataset (combined 4-cohort or single cohort).

    Replaces '?' missing markers and physiologically impossible 0s in `trestbps`/`chol`
    with NaN, deduplicates exact rows, and binarizes `num` (0 -> 0, >0 -> 1).
    When `dropna=False` (default), missing feature values are preserved so they can be
    imputed strictly inside training/CV folds with zero data leakage.
    """
    path = Path(dataset_path)
    if not path.exists():
        # Fall back to Cleveland-only file if combined dataset has not been built yet
        if path == DEFAULT_COMBINED_DATASET_PATH and DEFAULT_CLEVELAND_DATASET_PATH.exists():
            path = DEFAULT_CLEVELAND_DATASET_PATH
        else:
            raise FileNotFoundError(f"Dataset not found at: {path}")

    data = pd.read_csv(path, names=list(CLEVELAND_COLUMNS))
    cleaned = _clean_uci_dataframe(data)
    if dropna:
        cleaned = cleaned.dropna().reset_index(drop=True)
    return cleaned


def engineer_cardiovascular_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive domain-grounded cardiovascular features strictly from row-level vitals (zero leakage).

    Features added:
    - `hr_reserve_ratio`: heart rate relative to age-predicted max heart rate (220 - age)
    - `rate_pressure_product`: (thalach * trestbps) / 1000.0 (myocardial oxygen demand index)
    - `oldpeak_x_exang`: interaction between ST depression and exercise-induced angina
    - `age_x_oldpeak`: age-weighted ST depression interaction
    """
    enriched = df.copy()
    age = enriched["age"].astype(float)
    thalach = enriched["thalach"].astype(float)
    trestbps = enriched["trestbps"].astype(float)
    oldpeak = enriched["oldpeak"].astype(float)
    exang = enriched["exang"].astype(float)

    max_hr = np.maximum(220.0 - age, 1.0)
    enriched["hr_reserve_ratio"] = thalach / max_hr
    enriched["rate_pressure_product"] = (thalach * trestbps) / 1000.0
    enriched["oldpeak_x_exang"] = oldpeak * exang
    enriched["age_x_oldpeak"] = age * oldpeak
    return enriched


def engineer_wearable_array(X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
    """Pickle-safe transformer appending the 4 engineered features to a 7-column wearable matrix."""
    arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    # Column order matches HAZARD_FEATURE_COLUMNS:
    # 0: age, 1: sex, 2: trestbps, 3: chol, 4: thalach, 5: exang, 6: oldpeak
    age = arr[:, 0]
    trestbps = arr[:, 2]
    thalach = arr[:, 4]
    exang = arr[:, 5]
    oldpeak = arr[:, 6]

    max_hr = np.maximum(220.0 - age, 1.0)
    hr_reserve = (thalach / max_hr).reshape(-1, 1)
    rpp = ((thalach * trestbps) / 1000.0).reshape(-1, 1)
    oldpeak_x_exang = (oldpeak * exang).reshape(-1, 1)
    age_x_oldpeak = (age * oldpeak).reshape(-1, 1)
    return np.hstack([arr, hr_reserve, rpp, oldpeak_x_exang, age_x_oldpeak])


def preprocess_dataset(
    dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    feature_set: str = "wearable",
    include_engineered_features: bool = False,
) -> PreprocessedDataset:
    """Load, select features, optionally engineer domain features, split, impute, and scale."""
    data = load_cleveland_dataset(dataset_path, dropna=False)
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

    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train_original)
    X_test_imp = imputer.transform(X_test_original)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_imp)
    X_test = scaler.transform(X_test_imp)

    return PreprocessedDataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_names,
        X_train_original=X_train_original,
        X_test_original=X_test_original,
        scaler=scaler,
        imputer=imputer,
    )
