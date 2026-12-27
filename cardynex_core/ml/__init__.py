"""Machine learning model management, training, evaluation, and inference."""

from cardynex_core.ml.evaluation import (
    compute_feature_importance,
    compute_roc_data,
    create_comparison_table,
    evaluate_model,
)
from cardynex_core.ml.explainability import ShapExplainer
from cardynex_core.ml.inference import CardiovascularPredictor
from cardynex_core.ml.models import ModelRegistry, load_model, save_model
from cardynex_core.ml.training import (
    TrainingPipelineResult,
    create_decision_dataset,
    generate_decision_labels,
    generate_risk_probabilities,
    run_training_pipeline,
    train_decision_model,
    train_logistic_regression,
    train_random_forest,
    train_xgboost,
)

__all__ = [
    "ModelRegistry",
    "load_model",
    "save_model",
    "CardiovascularPredictor",
    "ShapExplainer",
    "evaluate_model",
    "create_comparison_table",
    "compute_feature_importance",
    "compute_roc_data",
    "TrainingPipelineResult",
    "train_logistic_regression",
    "train_random_forest",
    "train_xgboost",
    "generate_risk_probabilities",
    "generate_decision_labels",
    "create_decision_dataset",
    "train_decision_model",
    "run_training_pipeline",
]
