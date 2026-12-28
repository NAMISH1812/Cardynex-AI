"""Nested Stratified CV probability calibration benchmark (Uncalibrated vs. Platt Scaling vs. Isotonic Regression).

Evaluates both Wearable Logistic Regression and Clinical Soft-Voting Ensemble
strictly on the development split (keeping the final 20% holdout set completely
untouched) and without replacing any saved production model artifacts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PowerTransformer

from cardynex_core.config import (
    CLINICAL_CATEGORICAL_COLUMNS,
    CLINICAL_FEATURE_COLUMNS,
    DEFAULT_DATASET_PATH,
    HAZARD_FEATURE_COLUMNS,
)
from cardynex_core.data.preprocessing import (
    engineer_cardiovascular_features,
    engineer_wearable_array,
    load_cleveland_dataset,
)
from cardynex_core.ml.validation import (
    compute_calibration_data,
    compute_sensitivity_specificity,
    render_calibration_plot,
)
from cardynex_core.schemas import (
    CalibrationBenchmarkEntry,
    CalibrationComparisonReport,
    FoldMetrics,
)


def build_wearable_lr_pipeline() -> Pipeline:
    """Construct an unfitted Wearable Logistic Regression pipeline (7 raw vitals + 4 engineered)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("engineer", FunctionTransformer(engineer_wearable_array, validate=False)),
            ("power", PowerTransformer(method="yeo-johnson")),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]
    )


def build_clinical_ensemble_pipeline(
    sample_columns: Sequence[str],
    random_state: int = 42,
) -> Pipeline:
    """Construct an unfitted Clinical Soft-Voting Ensemble pipeline (13 clinical + 4 engineered + OHE)."""
    cat_cols = [c for c in CLINICAL_CATEGORICAL_COLUMNS if c in sample_columns]
    num_cols = [c for c in sample_columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("power", PowerTransformer(method="yeo-johnson")),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    lr = LogisticRegression(class_weight="balanced", max_iter=1000)
    lda = LinearDiscriminantAnalysis()
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=random_state,
    )
    et = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=random_state,
    )
    gb = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.04,
        max_depth=2,
        subsample=0.8,
        random_state=random_state,
    )
    ensemble = VotingClassifier(
        estimators=[
            ("lr", clone(lr)),
            ("lda", clone(lda)),
            ("rf", clone(rf)),
            ("et", clone(et)),
            ("gb", clone(gb)),
        ],
        voting="soft",
    )

    return Pipeline(
        steps=[
            ("engineer", FunctionTransformer(engineer_cardiovascular_features, validate=False)),
            ("preprocess", preprocessor),
            ("model", ensemble),
        ]
    )


def build_calibrated_estimator(
    base_pipeline: Pipeline,
    method: str,
    inner_splits: int = 5,
    random_state: int = 42,
) -> Any:
    """Wrap an unfitted base pipeline in CalibratedClassifierCV for Platt ('sigmoid') or Isotonic ('isotonic').

    Keeping the entire preprocessing + model Pipeline inside CalibratedClassifierCV
    ensures zero preprocessing or calibration leakage across inner CV folds.
    """
    if method == "uncalibrated":
        return clone(base_pipeline)
    if method not in ("sigmoid", "isotonic"):
        raise ValueError(
            f"Unsupported calibration method '{method}'. Use 'uncalibrated', 'sigmoid', or 'isotonic'."
        )
    inner_cv = StratifiedKFold(
        n_splits=inner_splits, shuffle=True, random_state=random_state
    )
    return CalibratedClassifierCV(
        estimator=clone(base_pipeline),
        method=method,
        cv=inner_cv,
    )


def evaluate_nested_cv_calibration(
    X_dev: Union[pd.DataFrame, np.ndarray],
    y_dev: Union[pd.Series, np.ndarray],
    make_base_pipeline: Callable[[], Pipeline],
    mode: str,
    base_model_name: str,
    method: str,
    outer_splits: int = 5,
    inner_splits: int = 5,
    n_bins: int = 10,
    random_state: int = 42,
) -> CalibrationBenchmarkEntry:
    """Evaluate one model + calibration configuration via strict Nested Stratified CV."""
    method_label = {
        "uncalibrated": "uncalibrated",
        "sigmoid": "platt_sigmoid",
        "isotonic": "isotonic",
    }[method]
    config_name = f"{base_model_name} ({method_label.replace('_', ' ').title()})"

    y_arr = np.asarray(y_dev, dtype=int)
    is_df = isinstance(X_dev, pd.DataFrame)
    X_obj = X_dev.reset_index(drop=True) if is_df else np.asarray(X_dev, dtype=float)

    outer_cv = StratifiedKFold(
        n_splits=outer_splits, shuffle=True, random_state=random_state
    )

    oof_probs = np.zeros(len(y_arr), dtype=float)
    oof_preds = np.zeros(len(y_arr), dtype=int)
    folds: List[FoldMetrics] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(outer_cv.split(X_obj, y_arr), start=1):
        X_tr = X_obj.iloc[tr_idx] if is_df else X_obj[tr_idx]
        X_va = X_obj.iloc[va_idx] if is_df else X_obj[va_idx]
        y_tr, y_va = y_arr[tr_idx], y_arr[va_idx]

        estimator = build_calibrated_estimator(
            base_pipeline=make_base_pipeline(),
            method=method,
            inner_splits=inner_splits,
            random_state=random_state + fold_idx,
        )
        estimator.fit(X_tr, y_tr)

        probs = estimator.predict_proba(X_va)[:, 1]
        preds = (probs >= 0.5).astype(int)

        oof_probs[va_idx] = probs
        oof_preds[va_idx] = preds

        sens, spec, cm = compute_sensitivity_specificity(y_va, preds)
        folds.append(
            FoldMetrics(
                fold=fold_idx,
                accuracy=round(float(accuracy_score(y_va, preds)), 4),
                sensitivity=round(sens, 4),
                specificity=round(spec, 4),
                f1=round(float(f1_score(y_va, preds, zero_division=0)), 4),
                roc_auc=round(float(roc_auc_score(y_va, probs)), 4),
                brier_score=round(float(brier_score_loss(y_va, probs)), 4),
                confusion_matrix=cm,
                decision_threshold=0.5,
            )
        )

    oof_acc = float(accuracy_score(y_arr, oof_preds))
    oof_sens, oof_spec, _ = compute_sensitivity_specificity(y_arr, oof_preds)
    oof_auc = float(roc_auc_score(y_arr, oof_probs))
    oof_brier = float(brier_score_loss(y_arr, oof_probs))

    cal_curve = compute_calibration_data(
        y_arr, oof_probs, model_name=config_name, n_bins=n_bins
    )

    def _mean_std(vals: List[float]) -> Tuple[float, float]:
        return round(float(np.mean(vals)), 4), round(float(np.std(vals, ddof=0)), 4)

    m_acc, s_acc = _mean_std([f.accuracy for f in folds])
    m_sens, s_sens = _mean_std([f.sensitivity for f in folds])
    m_spec, s_spec = _mean_std([f.specificity for f in folds])
    m_auc, s_auc = _mean_std([f.roc_auc for f in folds])
    m_brier, s_brier = _mean_std([f.brier_score for f in folds])

    return CalibrationBenchmarkEntry(
        mode=mode,
        base_model=base_model_name,
        calibration_method=method_label,
        config_name=config_name,
        outer_splits=outer_splits,
        inner_splits=inner_splits if method != "uncalibrated" else 0,
        mean_accuracy=m_acc,
        std_accuracy=s_acc,
        mean_sensitivity=m_sens,
        std_sensitivity=s_sens,
        mean_specificity=m_spec,
        std_specificity=s_spec,
        mean_roc_auc=m_auc,
        std_roc_auc=s_auc,
        mean_brier_score=m_brier,
        std_brier_score=s_brier,
        oof_accuracy=round(oof_acc, 4),
        oof_sensitivity=round(oof_sens, 4),
        oof_specificity=round(oof_spec, 4),
        oof_roc_auc=round(oof_auc, 4),
        oof_brier_score=round(oof_brier, 4),
        ece=cal_curve.expected_calibration_error,
        calibration_curve=cal_curve,
        folds=folds,
    )


def run_calibration_comparison(
    dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
    holdout_test_size: float = 0.2,
    outer_splits: int = 5,
    inner_splits: int = 5,
    n_bins: int = 10,
    include_plots: bool = False,
    wearable_plot_path: Optional[Union[str, Path]] = None,
    clinical_plot_path: Optional[Union[str, Path]] = None,
    image_format: str = "png",
    random_state: int = 42,
) -> CalibrationComparisonReport:
    """Compare Uncalibrated, Platt Scaling, and Isotonic Regression for both Wearable LR & Clinical Ensemble.

    Strictly reserves the final `holdout_test_size` (20%) split untouched and runs
    Nested Stratified CV solely on the remaining 80% development split. Does NOT
    overwrite any saved models on disk.
    """
    df = load_cleveland_dataset(dataset_path, dropna=False)
    y_all = df["num"].astype(int)

    # Lock away the final holdout split using the exact same stratified split seed
    dev_idx, holdout_idx = train_test_split(
        np.arange(len(df)),
        test_size=holdout_test_size,
        random_state=random_state,
        stratify=y_all,
    )
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    y_dev = y_all.iloc[dev_idx].reset_index(drop=True)

    X_dev_wearable = dev_df[list(HAZARD_FEATURE_COLUMNS)].to_numpy(dtype=float)
    X_dev_clinical = dev_df[list(CLINICAL_FEATURE_COLUMNS)].copy()
    clinical_enriched_cols = list(
        engineer_cardiovascular_features(X_dev_clinical.iloc[:1]).columns
    )

    entries: List[CalibrationBenchmarkEntry] = []

    # 3 Wearable Logistic Regression configurations
    for method in ("uncalibrated", "sigmoid", "isotonic"):
        entries.append(
            evaluate_nested_cv_calibration(
                X_dev=X_dev_wearable,
                y_dev=y_dev,
                make_base_pipeline=build_wearable_lr_pipeline,
                mode="wearable",
                base_model_name="Wearable Logistic Regression",
                method=method,
                outer_splits=outer_splits,
                inner_splits=inner_splits,
                n_bins=n_bins,
                random_state=random_state,
            )
        )

    # 3 Clinical Soft-Voting Ensemble configurations
    for method in ("uncalibrated", "sigmoid", "isotonic"):
        entries.append(
            evaluate_nested_cv_calibration(
                X_dev=X_dev_clinical,
                y_dev=y_dev,
                make_base_pipeline=lambda cols=clinical_enriched_cols: build_clinical_ensemble_pipeline(
                    sample_columns=cols, random_state=random_state
                ),
                mode="clinical",
                base_model_name="Clinical Soft-Voting Ensemble",
                method=method,
                outer_splits=outer_splits,
                inner_splits=inner_splits,
                n_bins=n_bins,
                random_state=random_state,
            )
        )

    wearable_entries = [e for e in entries if e.mode == "wearable"]
    clinical_entries = [e for e in entries if e.mode == "clinical"]

    # Recommend by lowest OOF Brier score (tie-broken by lowest ECE, highest OOF ROC-AUC)
    best_wearable = min(
        wearable_entries, key=lambda e: (e.oof_brier_score, e.ece, -e.oof_roc_auc)
    )
    best_clinical = min(
        clinical_entries, key=lambda e: (e.oof_brier_score, e.ece, -e.oof_roc_auc)
    )

    wearable_plot: Optional[Dict[str, Any]] = None
    clinical_plot: Optional[Dict[str, Any]] = None
    if include_plots or wearable_plot_path is not None:
        wearable_plot = render_calibration_plot(
            [e.calibration_curve for e in wearable_entries],
            output_path=wearable_plot_path,
            image_format=image_format,
            return_base64=include_plots,
        )
    if include_plots or clinical_plot_path is not None:
        clinical_plot = render_calibration_plot(
            [e.calibration_curve for e in clinical_entries],
            output_path=clinical_plot_path,
            image_format=image_format,
            return_base64=include_plots,
        )

    return CalibrationComparisonReport(
        total_dataset_rows=int(len(df)),
        dev_rows_used=int(len(dev_idx)),
        holdout_rows_untouched=int(len(holdout_idx)),
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        n_bins=n_bins,
        entries=entries,
        recommended_wearable=best_wearable.config_name,
        recommended_clinical=best_clinical.config_name,
        wearable_plot=wearable_plot,
        clinical_plot=clinical_plot,
    )
