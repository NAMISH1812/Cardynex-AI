"""SHAP explainability engine: individual explanations, contributions, rankings, and waterfall plots."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from cardynex_core.config import FEATURE_DISPLAY_NAMES, HAZARD_FEATURE_COLUMNS
from cardynex_core.ml.models import ModelRegistry
from cardynex_core.schemas import (
    FeatureContribution,
    FeatureImportanceRank,
    GlobalShapReport,
    IndividualExplanation,
    PatientMetrics,
    WaterfallPlotData,
    WaterfallStep,
)


def _import_shap() -> Any:
    try:
        import shap  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The `shap` package is required for SHAP explainability. "
            "Install it with `pip install shap`."
        ) from exc
    return shap


def _extract_positive_class(
    raw_shap_values: Any,
    expected_value: Any,
) -> Tuple[np.ndarray, float]:
    """Normalize SHAP outputs across SHAP versions for binary classification (class 1)."""
    if isinstance(raw_shap_values, list):
        # Legacy SHAP (<0.45): list of arrays [class_0_vals, class_1_vals]
        class_idx = 1 if len(raw_shap_values) > 1 else 0
        vals = np.asarray(raw_shap_values[class_idx], dtype=float)
    else:
        arr = np.asarray(raw_shap_values, dtype=float)
        if arr.ndim == 3:
            # Modern SHAP (>=0.45): shape (n_samples, n_features, n_classes)
            class_idx = 1 if arr.shape[2] > 1 else 0
            vals = arr[:, :, class_idx]
        elif arr.ndim == 2:
            vals = arr
        elif arr.ndim == 1:
            vals = arr.reshape(1, -1)
        else:
            raise ValueError(f"Unexpected SHAP values shape: {arr.shape}")

    if vals.ndim == 1:
        vals = vals.reshape(1, -1)

    exp_arr = np.asarray(expected_value, dtype=float).ravel()
    base_val = float(exp_arr[1] if exp_arr.size > 1 else exp_arr[0])
    return vals, base_val


def _direction_label(shap_val: float, eps: float = 1e-6) -> str:
    if shap_val > eps:
        return "increases_risk"
    if shap_val < -eps:
        return "decreases_risk"
    return "neutral"


def _build_waterfall_data(
    base_value: float,
    contributions: Sequence[FeatureContribution],
) -> WaterfallPlotData:
    """Build cumulative waterfall steps ordered from largest to smallest |SHAP|."""
    running = base_value
    steps: List[WaterfallStep] = []
    for item in contributions:
        start = running
        end = running + item.shap_value
        steps.append(
            WaterfallStep(
                feature=item.feature,
                display_name=item.display_name,
                feature_value=item.value,
                shap_value=round(item.shap_value, 6),
                cumulative_start=round(start, 6),
                cumulative_end=round(end, 6),
                direction=item.direction,
            )
        )
        running = end

    return WaterfallPlotData(
        base_value=round(base_value, 6),
        final_value=round(running, 6),
        steps=steps,
    )


def _build_summary_text(
    predicted_probability: float,
    base_value: float,
    top_risk: Sequence[FeatureContribution],
    top_protective: Sequence[FeatureContribution],
) -> str:
    parts = [
        f"Predicted cardiovascular risk is {predicted_probability:.2%} "
        f"(baseline population expectation: {base_value:.2%})."
    ]
    if top_risk:
        risk_str = ", ".join(
            f"{c.display_name}={c.value:g} ({c.shap_value:+.3f})"
            for c in top_risk[:3]
        )
        parts.append(f"Primary risk-increasing drivers: {risk_str}.")
    if top_protective:
        prot_str = ", ".join(
            f"{c.display_name}={c.value:g} ({c.shap_value:+.3f})"
            for c in top_protective[:3]
        )
        parts.append(f"Primary risk-reducing drivers: {prot_str}.")
    return " ".join(parts)


class ShapExplainer:
    """Frontend-independent SHAP explainability engine for Cardynex tree models."""

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        feature_names: Sequence[str] = HAZARD_FEATURE_COLUMNS,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.feature_names = list(feature_names)
        self._tree_explainer: Optional[Any] = None

    @property
    def tree_explainer(self) -> Any:
        if self._tree_explainer is None:
            shap = _import_shap()
            self._tree_explainer = shap.TreeExplainer(self.registry.hazard_model)
        return self._tree_explainer

    def reset(self) -> None:
        """Reset cached TreeExplainer (e.g. after retraining/reloading models)."""
        self._tree_explainer = None

    def explain_individual(
        self,
        metrics: PatientMetrics,
        include_waterfall_image: bool = False,
        output_path: Optional[Union[str, Path]] = None,
        image_format: str = "png",
        max_display: int = 7,
    ) -> IndividualExplanation:
        """Compute individual SHAP feature contributions, drivers, and waterfall data."""
        metrics.validate()
        feature_values = metrics.to_feature_list()
        X = np.array([feature_values], dtype=float)

        predicted_probability = float(self.registry.hazard_model.predict_proba(X)[0][1])
        raw_shap = self.tree_explainer.shap_values(X)
        shap_matrix, base_value = _extract_positive_class(
            raw_shap, self.tree_explainer.expected_value
        )
        row_shap = shap_matrix[0]

        total_abs = float(np.sum(np.abs(row_shap)))
        contributions: List[FeatureContribution] = []
        for feat_name, feat_val, s_val in zip(self.feature_names, feature_values, row_shap):
            s_float = float(s_val)
            abs_val = abs(s_float)
            pct = (abs_val / total_abs * 100.0) if total_abs > 0 else 0.0
            contributions.append(
                FeatureContribution(
                    feature=feat_name,
                    display_name=FEATURE_DISPLAY_NAMES.get(feat_name, feat_name),
                    value=float(feat_val),
                    shap_value=round(s_float, 6),
                    abs_shap_value=round(abs_val, 6),
                    direction=_direction_label(s_float),
                    contribution_pct=round(pct, 2),
                )
            )

        contributions.sort(key=lambda c: c.abs_shap_value, reverse=True)
        top_risk = [c for c in contributions if c.direction == "increases_risk"]
        top_protective = [c for c in contributions if c.direction == "decreases_risk"]

        waterfall = _build_waterfall_data(base_value, contributions)
        shap_sum = round(base_value + float(np.sum(row_shap)), 6)
        summary_text = _build_summary_text(
            predicted_probability, base_value, top_risk, top_protective
        )

        explanation = IndividualExplanation(
            metrics=metrics,
            base_value=round(base_value, 6),
            predicted_probability=round(predicted_probability, 6),
            shap_sum=shap_sum,
            contributions=contributions,
            top_risk_factors=top_risk,
            top_protective_factors=top_protective,
            waterfall=waterfall,
            summary_text=summary_text,
        )

        if include_waterfall_image or output_path is not None:
            rendered_waterfall = self.render_waterfall_plot(
                explanation=explanation,
                output_path=output_path,
                image_format=image_format,
                max_display=max_display,
                return_base64=include_waterfall_image,
            )
            explanation = IndividualExplanation(
                metrics=explanation.metrics,
                base_value=explanation.base_value,
                predicted_probability=explanation.predicted_probability,
                shap_sum=explanation.shap_sum,
                contributions=explanation.contributions,
                top_risk_factors=explanation.top_risk_factors,
                top_protective_factors=explanation.top_protective_factors,
                waterfall=rendered_waterfall,
                summary_text=explanation.summary_text,
            )

        return explanation

    def compute_feature_contributions(
        self,
        metrics: PatientMetrics,
    ) -> List[FeatureContribution]:
        """Return sorted per-feature SHAP contributions for a single patient."""
        return self.explain_individual(metrics).contributions

    def compute_importance_rankings(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        feature_names: Optional[Sequence[str]] = None,
    ) -> GlobalShapReport:
        """Compute global SHAP importance rankings (mean |SHAP|) over a dataset or batch."""
        names = list(feature_names) if feature_names is not None else list(self.feature_names)
        if isinstance(X, pd.DataFrame):
            if all(col in X.columns for col in names):
                X_array = X[names].to_numpy(dtype=float)
            else:
                X_array = X.to_numpy(dtype=float)
        else:
            X_array = np.asarray(X, dtype=float)

        if X_array.ndim == 1:
            X_array = X_array.reshape(1, -1)
        if X_array.shape[0] == 0:
            raise ValueError("Input dataset must contain at least one row for SHAP rankings.")
        if X_array.shape[1] != len(names):
            raise ValueError(
                f"Expected {len(names)} features ({names}), got {X_array.shape[1]}."
            )

        raw_shap = self.tree_explainer.shap_values(X_array)
        shap_matrix, base_value = _extract_positive_class(
            raw_shap, self.tree_explainer.expected_value
        )

        mean_abs = np.mean(np.abs(shap_matrix), axis=0)
        mean_signed = np.mean(shap_matrix, axis=0)
        total_mean_abs = float(np.sum(mean_abs))

        order = np.argsort(-mean_abs)
        rankings: List[FeatureImportanceRank] = []
        for rank_idx, col_idx in enumerate(order, start=1):
            feat = names[int(col_idx)]
            m_abs = float(mean_abs[int(col_idx)])
            m_signed = float(mean_signed[int(col_idx)])
            pct = (m_abs / total_mean_abs * 100.0) if total_mean_abs > 0 else 0.0
            rankings.append(
                FeatureImportanceRank(
                    rank=rank_idx,
                    feature=feat,
                    display_name=FEATURE_DISPLAY_NAMES.get(feat, feat),
                    mean_abs_shap=round(m_abs, 6),
                    mean_shap=round(m_signed, 6),
                    importance_pct=round(pct, 2),
                )
            )

        return GlobalShapReport(
            sample_count=int(X_array.shape[0]),
            base_value=round(base_value, 6),
            importance_rankings=rankings,
        )

    def render_waterfall_plot(
        self,
        explanation: IndividualExplanation,
        output_path: Optional[Union[str, Path]] = None,
        image_format: str = "png",
        max_display: int = 7,
        return_base64: bool = True,
    ) -> WaterfallPlotData:
        """Render a headless SHAP waterfall plot to disk and/or base64-encoded image."""
        shap = _import_shap()
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "The `matplotlib` package is required to render waterfall plot images. "
                "Install it with `pip install matplotlib`."
            ) from exc

        fmt = image_format.lower().lstrip(".")
        if fmt not in ("png", "svg"):
            raise ValueError(f"Unsupported image_format '{image_format}'. Use 'png' or 'svg'.")

        # Reorder contributions to original feature order for shap.Explanation
        contrib_by_feature = {c.feature: c for c in explanation.contributions}
        ordered_shap = np.array(
            [contrib_by_feature[f].shap_value for f in self.feature_names],
            dtype=float,
        )
        ordered_data = np.array(
            [contrib_by_feature[f].value for f in self.feature_names],
            dtype=float,
        )
        display_names = [
            FEATURE_DISPLAY_NAMES.get(f, f) for f in self.feature_names
        ]

        shap_exp = shap.Explanation(
            values=ordered_shap,
            base_values=explanation.base_value,
            data=ordered_data,
            feature_names=display_names,
        )

        fig = plt.figure(figsize=(9, 5))
        try:
            shap.plots.waterfall(shap_exp, max_display=max_display, show=False)
            plt.tight_layout()

            saved_path_str: Optional[str] = None
            if output_path is not None:
                path = Path(output_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(path, format=fmt, dpi=150, bbox_inches="tight")
                saved_path_str = str(path)

            encoded: Optional[str] = None
            if return_base64:
                buf = io.BytesIO()
                plt.savefig(buf, format=fmt, dpi=150, bbox_inches="tight")
                buf.seek(0)
                encoded = base64.b64encode(buf.read()).decode("ascii")
        finally:
            plt.close(fig)
            plt.close("all")

        return WaterfallPlotData(
            base_value=explanation.waterfall.base_value,
            final_value=explanation.waterfall.final_value,
            steps=explanation.waterfall.steps,
            image_base64=encoded,
            image_format=fmt if (encoded or saved_path_str) else None,
            image_path=saved_path_str,
        )
