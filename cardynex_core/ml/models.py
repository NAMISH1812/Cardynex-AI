"""Model persistence and lazy-loading registry for Cardynex ML artifacts."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Optional, Union

import joblib

from cardynex_core.config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_DECISION_MODEL_PATH,
    DEFAULT_HAZARD_MODEL_PATH,
)


def save_model(model: Any, filepath: Union[str, Path]) -> Path:
    """Serialize a trained model to disk using joblib."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(filepath: Union[str, Path]) -> Any:
    """Load a serialized joblib model from disk."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at: {path}")
    return joblib.load(path)


class ModelRegistry:
    """Lazy-loading, cached registry for the hazard and decision ML models.

    If serialized `.pkl` artifacts cannot be unpickled due to a scikit-learn
    version mismatch and `auto_train_fallback=True`, fresh equivalent models
    are trained in memory from `dataset_path`.
    """

    def __init__(
        self,
        hazard_model_path: Union[str, Path] = DEFAULT_HAZARD_MODEL_PATH,
        decision_model_path: Union[str, Path] = DEFAULT_DECISION_MODEL_PATH,
        hazard_model: Optional[Any] = None,
        decision_model: Optional[Any] = None,
        dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
        auto_train_fallback: bool = True,
    ) -> None:
        self.hazard_model_path = Path(hazard_model_path)
        self.decision_model_path = Path(decision_model_path)
        self.dataset_path = Path(dataset_path)
        self.auto_train_fallback = auto_train_fallback
        self._hazard_model = hazard_model
        self._decision_model = decision_model

    def _train_fallback_models(self) -> None:
        """Train equivalent in-memory Soft-Voting Ensemble and decision models when pickle ABI mismatches."""
        from cardynex_core.data.preprocessing import preprocess_dataset
        from cardynex_core.ml.training import (
            create_decision_dataset,
            generate_decision_labels,
            generate_risk_probabilities,
            train_decision_model,
            train_soft_voting_ensemble,
        )

        dataset = preprocess_dataset(dataset_path=self.dataset_path, random_state=42)
        hazard = train_soft_voting_ensemble(
            dataset.X_train_original,
            dataset.y_train,
            random_state=42,
        )
        risk_probs = generate_risk_probabilities(
            hazard, dataset.X_test_original.to_numpy(dtype=float)
        )
        decision_labels = generate_decision_labels(risk_probs)
        decision_features = create_decision_dataset(dataset.X_test_original, risk_probs)
        decision = train_decision_model(decision_features, decision_labels, random_state=42)

        self._hazard_model = hazard
        self._decision_model = decision

    def _load_or_fallback(self, path: Path, attr: str) -> Any:
        try:
            model = load_model(path)
            setattr(self, attr, model)
            return model
        except (TypeError, ValueError, AttributeError, ModuleNotFoundError) as exc:
            if not self.auto_train_fallback or not self.dataset_path.exists():
                raise
            warnings.warn(
                f"Failed to unpickle model at {path} ({exc}); "
                "falling back to in-memory training from dataset.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._train_fallback_models()
            return getattr(self, attr)

    @property
    def hazard_model(self) -> Any:
        if self._hazard_model is None:
            return self._load_or_fallback(self.hazard_model_path, "_hazard_model")
        return self._hazard_model

    @property
    def decision_model(self) -> Any:
        if self._decision_model is None:
            return self._load_or_fallback(self.decision_model_path, "_decision_model")
        return self._decision_model

    def reload(self) -> None:
        """Clear cached models so they are reloaded from disk on next access."""
        self._hazard_model = None
        self._decision_model = None
