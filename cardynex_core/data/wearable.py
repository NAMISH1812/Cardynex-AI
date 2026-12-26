"""Wearable CSV ingestion, validation, cleaning, and synthetic telemetry generation."""

from __future__ import annotations

import io
import random
import time
from pathlib import Path
from typing import Iterator, Optional, Tuple, Union

import pandas as pd

from cardynex_core.config import HAZARD_FEATURE_COLUMNS
from cardynex_core.schemas import PatientMetrics


def clean_wearable_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Validate required wearable columns, coerce numeric types, and drop invalid rows.

    Returns:
        Tuple of (cleaned_dataframe, dropped_row_count).

    Raises:
        ValueError: If required columns are missing or no valid rows remain.
    """
    required = list(HAZARD_FEATURE_COLUMNS)
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required wearable columns: {', '.join(missing)}")

    cleaned = df.copy()
    initial_count = len(cleaned)

    for col in required:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.dropna(subset=required).reset_index(drop=True)
    dropped = initial_count - len(cleaned)

    if len(cleaned) == 0:
        raise ValueError("No valid rows remaining after cleaning wearable data.")

    return cleaned, dropped


def load_wearable_csv(
    source: Union[str, Path, io.IOBase],
    is_csv_content: bool = False,
) -> Tuple[pd.DataFrame, int]:
    """Load and clean wearable CSV data from a file path, file-like object, or raw CSV string."""
    if is_csv_content and isinstance(source, str):
        df = pd.read_csv(io.StringIO(source))
    else:
        df = pd.read_csv(source)
    return clean_wearable_dataframe(df)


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
