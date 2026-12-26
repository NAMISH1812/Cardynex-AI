"""Frontend-independent model evaluation, ROC analysis, and feature importance."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from cardynex_core.schemas import ModelEvaluation


def evaluate_model(
    model: Any,
    X_test: Union[np.ndarray, pd.DataFrame],
    y_test: Union[pd.Series, np.ndarray],
    model_name: str = "model",
) -> ModelEvaluation:
    """Compute classification metrics (accuracy, recall, F1, false negatives, ROC-AUC)."""
    predictions = model.predict(X_test)
    cm = confusion_matrix(y_test, predictions)
    false_negatives = int(cm[1][0]) if cm.shape == (2, 2) else 0

    roc_auc = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)[:, 1]
        try:
            roc_auc = round(float(roc_auc_score(y_test, probs)), 4)
        except ValueError:
            roc_auc = None

    return ModelEvaluation(
        model_name=model_name,
        accuracy=round(float(accuracy_score(y_test, predictions)), 4),
        recall=round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        f1=round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        false_negatives=false_negatives,
        roc_auc=roc_auc,
        confusion_matrix=cm.tolist(),
    )


def create_comparison_table(evaluations: Sequence[ModelEvaluation]) -> pd.DataFrame:
    """Build a rounded comparison DataFrame from a list of ModelEvaluation objects."""
    rows = [
        {
            "Model": e.model_name,
            "accuracy": e.accuracy,
            "recall": e.recall,
            "f1": e.f1,
            "false_negatives": e.false_negatives,
            "roc_auc": e.roc_auc,
        }
        for e in evaluations
    ]
    return pd.DataFrame(rows).round(4)


def compute_feature_importance(
    model: Any,
    feature_names: Sequence[str],
) -> List[Dict[str, Any]]:
    """Return sorted feature importances as JSON-serializable records."""
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Model does not expose `feature_importances_` attribute.")

    importances = model.feature_importances_
    ranked = sorted(
        zip(feature_names, importances),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [
        {"feature": str(name), "importance": round(float(score), 6)}
        for name, score in ranked
    ]


def compute_roc_data(
    models: Dict[str, Any],
    X_test: Union[np.ndarray, pd.DataFrame],
    y_test: Union[pd.Series, np.ndarray],
) -> Dict[str, Dict[str, Any]]:
    """Compute ROC curve coordinates and AUC scores for one or more models without plotting."""
    results: Dict[str, Dict[str, Any]] = {}
    for name, model in models.items():
        probs = model.predict_proba(X_test)[:, 1]
        fpr, tpr, thresholds = roc_curve(y_test, probs)
        auc = float(roc_auc_score(y_test, probs))
        results[name] = {
            "auc": round(auc, 4),
            "fpr": [round(float(v), 6) for v in fpr],
            "tpr": [round(float(v), 6) for v in tpr],
            "thresholds": [round(float(v), 6) if np.isfinite(v) else None for v in thresholds],
        }
    return results
