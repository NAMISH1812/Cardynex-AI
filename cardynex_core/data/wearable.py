"""Wearable CSV and JSON ingestion, validation, cleaning, and synthetic telemetry generation."""

from __future__ import annotations

import io
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from cardynex_core.config import HAZARD_FEATURE_COLUMNS
from cardynex_core.schemas import MissingClinicalFeaturesError, PatientMetrics

# Friendly alias mapping so JSON/CSV wearable payloads can use either clinical
# Cleveland column names or human-readable vital names.
WEARABLE_COLUMN_ALIASES: Dict[str, str] = {
    "blood_pressure": "trestbps",
    "bp": "trestbps",
    "resting_bp": "trestbps",
    "cholesterol": "chol",
    "heart_rate": "thalach",
    "hr": "thalach",
    "max_heart_rate": "thalach",
    "exercise_angina": "exang",
    "st_depression": "oldpeak",
}


def normalize_wearable_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize friendly vital column aliases to the canonical 7 hazard feature names."""
    renamed = df.copy()
    rename_map: Dict[str, str] = {}
    existing = set(renamed.columns)
    for col in renamed.columns:
        lower = str(col).strip().lower()
        target = WEARABLE_COLUMN_ALIASES.get(lower, lower)
        if target != col and target not in existing:
            rename_map[col] = target
            existing.add(target)
    if rename_map:
        renamed = renamed.rename(columns=rename_map)
    return renamed


def clean_wearable_dataframe(
    df: pd.DataFrame,
    strict: bool = False,
) -> Tuple[pd.DataFrame, int]:
    """Validate required wearable columns, coerce numeric types, and reject or drop invalid rows.

    When `strict=True`, raises `MissingClinicalFeaturesError` if any row contains a
    missing, non-numeric, or non-finite value in any required column.
    When `strict=False` (default), drops incomplete rows so no incomplete row ever
    reaches inference, and raises `MissingClinicalFeaturesError` if no valid rows remain.
    """
    cleaned = normalize_wearable_columns(df)
    required = list(HAZARD_FEATURE_COLUMNS)
    missing = [col for col in required if col not in cleaned.columns]
    if missing:
        raise MissingClinicalFeaturesError(missing, context="wearable batch prediction")

    initial_count = len(cleaned)
    missing_value_cols: List[str] = []

    for col in required:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        # Treat +/-inf as invalid/missing
        cleaned.loc[~np.isfinite(cleaned[col]), col] = np.nan
        if cleaned[col].isna().any():
            missing_value_cols.append(col)

    if strict and missing_value_cols:
        raise MissingClinicalFeaturesError(
            missing_value_cols, context="strict wearable batch prediction"
        )

    cleaned = cleaned.dropna(subset=required).reset_index(drop=True)
    dropped = initial_count - len(cleaned)

    if len(cleaned) == 0:
        raise MissingClinicalFeaturesError(
            missing_value_cols or required,
            context="wearable batch prediction (no valid rows remaining)",
        )

    return cleaned, dropped


def load_wearable_csv(
    source: Union[str, Path, io.IOBase],
    is_csv_content: bool = False,
) -> Tuple[pd.DataFrame, int]:
    """Load and clean wearable CSV data from a file path, file-like object, or raw CSV string."""
    df = load_raw_wearable_csv(source, is_csv_content=is_csv_content)
    return clean_wearable_dataframe(df)


def load_raw_wearable_csv(
    source: Union[str, Path, io.IOBase],
    is_csv_content: bool = False,
) -> pd.DataFrame:
    """Load raw (uncleaned) wearable CSV data with normalized column names."""
    if is_csv_content and isinstance(source, str):
        df = pd.read_csv(io.StringIO(source))
    else:
        df = pd.read_csv(source)
    return normalize_wearable_columns(df)


def _extract_json_records(payload: Any) -> List[Dict[str, Any]]:
    """Extract a list of record dicts from supported JSON structures."""
    if isinstance(payload, list):
        if not all(isinstance(item, dict) for item in payload):
            raise ValueError("JSON array must contain object records.")
        return payload
    if isinstance(payload, dict):
        for key in ("records", "data", "readings", "items"):
            if key in payload and isinstance(payload[key], list):
                return _extract_json_records(payload[key])
        # Treat a flat dict as a single wearable record
        return [payload]
    raise ValueError("Unsupported JSON payload structure for wearable data.")


def load_raw_wearable_json(
    source: Union[str, Path, io.IOBase, Dict[str, Any], List[Dict[str, Any]]],
    is_json_content: bool = False,
) -> pd.DataFrame:
    """Load raw (uncleaned) wearable JSON data from a file, string, stream, list, or dict."""
    if isinstance(source, (list, dict)):
        payload = source
    elif isinstance(source, io.IOBase):
        payload = json.load(source)
    elif is_json_content and isinstance(source, str):
        payload = json.loads(source)
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Wearable JSON file not found at: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))

    records = _extract_json_records(payload)
    if len(records) == 0:
        raise ValueError("Wearable JSON payload contains no records.")
    return normalize_wearable_columns(pd.DataFrame(records))


def load_wearable_json(
    source: Union[str, Path, io.IOBase, Dict[str, Any], List[Dict[str, Any]]],
    is_json_content: bool = False,
) -> Tuple[pd.DataFrame, int]:
    """Load and clean wearable JSON data from a file path, JSON string, stream, list, or dict."""
    df = load_raw_wearable_json(source, is_json_content=is_json_content)
    return clean_wearable_dataframe(df)


def load_raw_wearable_data(
    source: Union[str, Path, io.IOBase, pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]],
    input_format: str = "auto",
    is_raw_content: bool = False,
) -> pd.DataFrame:
    """Unified raw loader supporting CSV, JSON, DataFrames, and Python dicts/lists."""
    if isinstance(source, pd.DataFrame):
        return normalize_wearable_columns(source)
    if isinstance(source, (list, dict)):
        return load_raw_wearable_json(source)

    fmt = input_format.lower()
    if fmt == "auto":
        if is_raw_content and isinstance(source, str):
            stripped = source.lstrip()
            fmt = "json" if stripped.startswith(("{", "[")) else "csv"
        elif isinstance(source, (str, Path)):
            suffix = Path(source).suffix.lower()
            fmt = "json" if suffix == ".json" else "csv"
        else:
            fmt = "csv"

    if fmt == "json":
        return load_raw_wearable_json(source, is_json_content=is_raw_content)
    if fmt == "csv":
        return load_raw_wearable_csv(source, is_csv_content=is_raw_content)
    raise ValueError(f"Unsupported input_format '{input_format}'. Use 'auto', 'csv', or 'json'.")


def generate_simulated_metrics(
    rng: Optional[random.Random] = None,
) -> PatientMetrics:
    """Generate a single simulated wearable cardiovascular reading."""
    r = rng or random
    return PatientMetrics(
        age=r.randint(40, 70),
        sex=r.randint(0, 1),
        blood_pressure=r.randint(110, 180),
        cholesterol=r.randint(150, 320),
        heart_rate=r.randint(60, 180),
        exang=r.randint(0, 1),
        oldpeak=round(r.uniform(0.0, 4.0), 1),
    )


def simulate_wearable_readings(
    count: int = 10,
    interval_seconds: float = 0.0,
    seed: Optional[int] = None,
) -> Iterator[PatientMetrics]:
    """Yield a bounded stream of simulated wearable readings.

    Unlike the legacy infinite-loop script, this generator is bounded by `count`
    and supports deterministic seeding and zero-delay execution for testing and
    agent workflows.
    """
    if count < 0:
        raise ValueError("count must be non-negative")
    rng = random.Random(seed) if seed is not None else random.Random()
    for i in range(count):
        yield generate_simulated_metrics(rng=rng)
        if interval_seconds > 0 and i < count - 1:
            time.sleep(interval_seconds)
