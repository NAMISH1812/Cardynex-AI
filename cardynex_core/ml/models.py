"""Model persistence and lazy-loading registry for Cardynex ML artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import joblib

from cardynex_core.config import (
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
    """Lazy-loading, cached registry for the hazard and decision ML models."""

    def __init__(
        self,
        hazard_model_path: Union[str, Path] = DEFAULT_HAZARD_MODEL_PATH,
        decision_model_path: Union[str, Path] = DEFAULT_DECISION_MODEL_PATH,
        hazard_model: Optional[Any] = None,
        decision_model: Optional[Any] = None,
    ) -> None:
        self.hazard_model_path = Path(hazard_model_path)
        self.decision_model_path = Path(decision_model_path)
        self._hazard_model = hazard_model
        self._decision_model = decision_model

    @property
    def hazard_model(self) -> Any:
        if self._hazard_model is None:
            self._hazard_model = load_model(self.hazard_model_path)
        return self._hazard_model

    @property
    def decision_model(self) -> Any:
        if self._decision_model is None:
            self._decision_model = load_model(self.decision_model_path)
        return self._decision_model

    def reload(self) -> None:
        """Clear cached models so they are reloaded from disk on next access."""
        self._hazard_model = None
        self._decision_model = None
