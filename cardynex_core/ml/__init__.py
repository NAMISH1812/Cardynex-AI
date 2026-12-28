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

try:
    from cardynex_core.ml.calibration import (
        build_calibrated_estimator,
        build_clinical_ensemble_pipeline,
        build_wearable_lr_pipeline,
        evaluate_nested_cv_calibration,
        run_calibration_comparison,
    )
except ImportError:  # pragma: no cover - excluded in slim runtime skill bundles
    build_calibrated_estimator = None  # type: ignore[assignment]
    build_clinical_ensemble_pipeline = None  # type: ignore[assignment]
    build_wearable_lr_pipeline = None  # type: ignore[assignment]
    evaluate_nested_cv_calibration = None  # type: ignore[assignment]
    run_calibration_comparison = None  # type: ignore[assignment]

try:
    from cardynex_core.ml.training import (
        TrainingPipelineResult,
        create_decision_dataset,
        generate_decision_labels,
        generate_risk_probabilities,
        run_training_pipeline,
        train_clinical_soft_voting_ensemble,
        train_decision_model,
        train_logistic_regression,
        train_random_forest,
        train_soft_voting_ensemble,
        train_wearable_logistic_regression,
        train_xgboost,
    )
except ImportError:  # pragma: no cover - excluded in slim runtime skill bundles
    TrainingPipelineResult = None  # type: ignore[assignment]
    create_decision_dataset = None  # type: ignore[assignment]
    generate_decision_labels = None  # type: ignore[assignment]
    generate_risk_probabilities = None  # type: ignore[assignment]
    run_training_pipeline = None  # type: ignore[assignment]
    train_clinical_soft_voting_ensemble = None  # type: ignore[assignment]
    train_decision_model = None  # type: ignore[assignment]
    train_logistic_regression = None  # type: ignore[assignment]
    train_random_forest = None  # type: ignore[assignment]
    train_soft_voting_ensemble = None  # type: ignore[assignment]
    train_wearable_logistic_regression = None  # type: ignore[assignment]
    train_xgboost = None  # type: ignore[assignment]

try:
    from cardynex_core.ml.validation import (
        compute_calibration_data,
        compute_sensitivity_specificity,
        cross_validate_model,
        render_calibration_plot,
        run_data_leakage_checks,
        run_model_validation_suite,
    )
except ImportError:  # pragma: no cover - excluded in slim runtime skill bundles
    compute_calibration_data = None  # type: ignore[assignment]
    compute_sensitivity_specificity = None  # type: ignore[assignment]
    cross_validate_model = None  # type: ignore[assignment]
    render_calibration_plot = None  # type: ignore[assignment]
    run_data_leakage_checks = None  # type: ignore[assignment]
    run_model_validation_suite = None  # type: ignore[assignment]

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
    "train_wearable_logistic_regression",
    "train_soft_voting_ensemble",
    "train_clinical_soft_voting_ensemble",
    "train_xgboost",
    "generate_risk_probabilities",
    "generate_decision_labels",
    "create_decision_dataset",
    "train_decision_model",
    "run_training_pipeline",
    "compute_sensitivity_specificity",
    "compute_calibration_data",
    "render_calibration_plot",
    "cross_validate_model",
    "run_data_leakage_checks",
    "run_model_validation_suite",
    "build_wearable_lr_pipeline",
    "build_clinical_ensemble_pipeline",
    "build_calibrated_estimator",
    "evaluate_nested_cv_calibration",
    "run_calibration_comparison",
]
