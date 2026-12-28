"""Configuration constants, feature definitions, and clinical thresholds for Cardynex Core."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

# Default repository paths (resolved relative to package parent directory)
PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "dataset"
DEFAULT_CLEVELAND_DATASET_PATH = DEFAULT_DATASET_DIR / "processed.cleveland.data"
DEFAULT_COMBINED_DATASET_PATH = DEFAULT_DATASET_DIR / "processed.combined.data"
DEFAULT_DATASET_PATH = DEFAULT_COMBINED_DATASET_PATH
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_WEARABLE_MODEL_PATH = DEFAULT_MODELS_DIR / "wearable_logistic_regression.pkl"
DEFAULT_CLINICAL_MODEL_PATH = DEFAULT_MODELS_DIR / "clinical_soft_voting_ensemble.pkl"
DEFAULT_HAZARD_MODEL_PATH = DEFAULT_WEARABLE_MODEL_PATH
DEFAULT_DECISION_MODEL_PATH = DEFAULT_MODELS_DIR / "decision_random_forest.pkl"
# Privacy-first defaults: in-memory SQLite processing & external API calls disabled
DEFAULT_PERSISTENT_DB_PATH = REPO_ROOT / "database" / "users.db"
DEFAULT_DB_PATH: str = ":memory:"
DEFAULT_ALLOW_EXTERNAL_API: bool = False
DEFAULT_IN_MEMORY_ONLY: bool = True

# All 4 official UCI Heart Disease hospital cohort files
UCI_COHORT_FILES: Tuple[str, ...] = (
    "processed.cleveland.data",
    "processed.hungarian.data",
    "processed.switzerland.data",
    "processed.va.data",
)

# UCI Cleveland Heart Disease dataset schema
CLEVELAND_COLUMNS: Tuple[str, ...] = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
)

# 7 core features used by the cardiovascular wearable hazard model
HAZARD_FEATURE_COLUMNS: Tuple[str, ...] = (
    "age",
    "sex",
    "trestbps",
    "chol",
    "thalach",
    "exang",
    "oldpeak",
)

# Full 13 clinical features in the UCI Cleveland Heart Disease dataset
CLINICAL_FEATURE_COLUMNS: Tuple[str, ...] = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
)

# Multi-class categorical columns in full clinical mode (one-hot encoded inside CV folds)
CLINICAL_CATEGORICAL_COLUMNS: Tuple[str, ...] = (
    "cp",
    "restecg",
    "slope",
    "thal",
)

# Human-readable clinical labels for SHAP explanations and reports
FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "age": "Age (years)",
    "sex": "Sex (1=Male, 0=Female)",
    "trestbps": "Resting Blood Pressure (mmHg)",
    "chol": "Serum Cholesterol (mg/dL)",
    "thalach": "Heart Rate (bpm)",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression (Oldpeak)",
}

# 4 features used by the decision intelligence model
DECISION_FEATURE_COLUMNS: Tuple[str, ...] = (
    "heart_rate",
    "blood_pressure",
    "cholesterol",
    "risk_probability",
)

# Decision code to clean, frontend-independent recommendation text
DECISION_MAP: Dict[int, str] = {
    0: "Continue Monitoring",
    1: "Rest Recommended",
    2: "Seek Medical Attention",
    3: "Emergency Alert",
}

# Risk & Alert thresholds extracted from Cardynex-AI
DECISION_LABEL_THRESHOLDS: Tuple[float, float, float] = (0.30, 0.60, 0.80)

ALERT_CRITICAL_THRESHOLD: float = 0.85
ALERT_HIGH_THRESHOLD: float = 0.60

HEALTH_STATUS_CRITICAL_THRESHOLD: float = 0.80
HEALTH_STATUS_HIGH_THRESHOLD: float = 0.60
HEALTH_STATUS_MODERATE_THRESHOLD: float = 0.30

RISK_LEVEL_HIGH_THRESHOLD: float = 0.80
RISK_LEVEL_MODERATE_THRESHOLD: float = 0.50

# Default LLM Assistant settings
DEFAULT_LLM_MODEL: str = "llama-3.3-70b-versatile"
DEFAULT_LLM_TEMPERATURE: float = 0.3
DEFAULT_LLM_MAX_TOKENS: int = 600
DEFAULT_LLM_TIMEOUT_SECONDS: int = 60
