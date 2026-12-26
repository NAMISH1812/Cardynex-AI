"""Model training pipelines for cardiovascular hazard prediction and decision intelligence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from cardynex_core.config import (
    DECISION_LABEL_THRESHOLDS,
    DEFAULT_DATASET_PATH,
    DEFAULT_DECISION_MODEL_PATH,
    DEFAULT_HAZARD_MODEL_PATH,
)
from cardynex_core.data.preprocessing import preprocess_dataset
from cardynex_core.ml.evaluation import (
    compute_feature_importance,
    compute_roc_data,
    evaluate_model,
)
from cardynex_core.ml.models import save_model
from cardynex_core.schemas import ModelEvaluation


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: Union[pd.Series, np.ndarray],
) -> LogisticRegression:
    """Train a baseline Logistic Regression classifier."""
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model


def train_random_forest(
    X_train: np.ndarray,
    y_train: Union[pd.Series, np.ndarray],
    n_estimators: int = 100,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train the primary Random Forest cardiovascular hazard classifier."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(
    X_train: np.ndarray,
    y_train: Union[pd.Series, np.ndarray],
    random_state: int = 42,
) -> Any:
    """Train an XGBoost classifier (requires optional `xgboost` package)."""
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "xgboost is not installed. Install it with `pip install xgboost` to train XGBoost models."
        ) from exc

    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def generate_risk_probabilities(model: Any, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
    """Return positive-class cardiovascular risk probabilities."""
    probabilities = model.predict_proba(X)
    return probabilities[:, 1]


def generate_decision_labels(
    risk_probabilities: Sequence[float],
    thresholds: Sequence[float] = DECISION_LABEL_THRESHOLDS,
) -> List[int]:
    """Map continuous risk probabilities to 4 discrete clinical action classes (0..3)."""
    t0, t1, t2 = thresholds
    labels: List[int] = []
    for risk in risk_probabilities:
        if risk < t0:
            labels.append(0)
        elif risk < t1:
            labels.append(1)
        elif risk < t2:
            labels.append(2)
        else:
            labels.append(3)
    return labels


def create_decision_dataset(
    X_original: pd.DataFrame,
    risk_probabilities: Sequence[float],
) -> pd.DataFrame:
    """Build the 4-feature dataset consumed by the decision intelligence classifier."""
    return pd.DataFrame(
        {
            "heart_rate": X_original["thalach"].values,
            "blood_pressure": X_original["trestbps"].values,
            "cholesterol": X_original["chol"].values,
            "risk_probability": np.asarray(risk_probabilities, dtype=float),
        }
    )


def train_decision_model(
    X: pd.DataFrame,
    y: Sequence[int],
    n_estimators: int = 100,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train the Random Forest decision intelligence model."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
    )
    model.fit(X, y)
    return model


@dataclass
class TrainingPipelineResult:
    """Structured result of running the end-to-end Cardynex training & evaluation pipeline."""

    evaluations: List[ModelEvaluation]
    feature_importance: List[Dict[str, Any]]
    roc_curves: Dict[str, Dict[str, Any]]
    saved_hazard_model_path: Optional[str] = None
    saved_decision_model_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evaluations": [e.to_dict() for e in self.evaluations],
            "feature_importance": self.feature_importance,
            "roc_curves": self.roc_curves,
            "saved_hazard_model_path": self.saved_hazard_model_path,
            "saved_decision_model_path": self.saved_decision_model_path,
        }


def run_training_pipeline(
    dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
    save_artifacts: bool = False,
    hazard_model_path: Union[str, Path] = DEFAULT_HAZARD_MODEL_PATH,
    decision_model_path: Union[str, Path] = DEFAULT_DECISION_MODEL_PATH,
    include_xgboost: bool = False,
    random_state: int = 42,
) -> TrainingPipelineResult:
    """Execute full preprocessing, model training, evaluation, and optional persistence."""
    dataset = preprocess_dataset(dataset_path=dataset_path, random_state=random_state)

    models: Dict[str, Any] = {
        "Logistic Regression": train_logistic_regression(dataset.X_train, dataset.y_train),
        "Random Forest": train_random_forest(
            dataset.X_train, dataset.y_train, random_state=random_state
        ),
    }

    if include_xgboost:
        models["XGBoost"] = train_xgboost(
            dataset.X_train, dataset.y_train, random_state=random_state
        )

    evaluations = [
        evaluate_model(model, dataset.X_test, dataset.y_test, model_name=name)
        for name, model in models.items()
    ]

    rf_model = models["Random Forest"]
    feature_importance = compute_feature_importance(rf_model, dataset.feature_names)
    roc_curves = compute_roc_data(models, dataset.X_test, dataset.y_test)

    risk_probabilities = generate_risk_probabilities(rf_model, dataset.X_test)
    decision_labels = generate_decision_labels(risk_probabilities)
    decision_features = create_decision_dataset(dataset.X_test_original, risk_probabilities)
    decision_model = train_decision_model(
        decision_features, decision_labels, random_state=random_state
    )

    saved_hazard: Optional[str] = None
    saved_decision: Optional[str] = None
    if save_artifacts:
        saved_hazard = str(save_model(rf_model, hazard_model_path))
        saved_decision = str(save_model(decision_model, decision_model_path))

    return TrainingPipelineResult(
        evaluations=evaluations,
        feature_importance=feature_importance,
        roc_curves=roc_curves,
        saved_hazard_model_path=saved_hazard,
        saved_decision_model_path=saved_decision,
    )
