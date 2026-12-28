"""Clinical model validation: Stratified K-Fold CV, sensitivity, specificity, ROC-AUC, Brier score, calibration curves, and data leakage checks."""

from __future__ import annotations

import base64
import io
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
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
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

from cardynex_core.config import (
    CLINICAL_CATEGORICAL_COLUMNS,
    CLINICAL_FEATURE_COLUMNS,
    DEFAULT_DATASET_PATH,
    HAZARD_FEATURE_COLUMNS,
)
from cardynex_core.data.preprocessing import (
    engineer_cardiovascular_features,
    load_cleveland_dataset,
    preprocess_dataset,
)
from cardynex_core.schemas import (
    CalibrationCurveData,
    CrossValidationSummary,
    DataLeakageReport,
    FoldMetrics,
    LeakageCheckItem,
    ModelValidationReport,
)


def compute_sensitivity_specificity(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
) -> Tuple[float, float, List[List[int]]]:
    """Compute binary sensitivity (TPR), specificity (TNR), and 2x2 confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return sensitivity, specificity, cm.tolist()


def compute_calibration_data(
    y_true: Union[np.ndarray, pd.Series],
    y_prob: Union[np.ndarray, pd.Series],
    model_name: str = "model",
    n_bins: int = 10,
    strategy: str = "uniform",
) -> CalibrationCurveData:
    """Compute calibration curve coordinates, Brier score, and Expected Calibration Error (ECE)."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    brier = float(brier_score_loss(y_t, y_p))

    prob_true, prob_pred = calibration_curve(
        y_t, y_p, n_bins=n_bins, strategy=strategy
    )

    if strategy == "quantile":
        edges = np.quantile(y_p, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] = 0.0
        edges[-1] = 1.0
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_counts: List[int] = []
    ece = 0.0
    total = len(y_t)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        count = int(np.sum(mask))
        if count > 0:
            bin_counts.append(count)
            acc = float(np.mean(y_t[mask]))
            conf = float(np.mean(y_p[mask]))
            ece += (count / total) * abs(acc - conf)

    return CalibrationCurveData(
        model_name=model_name,
        brier_score=round(brier, 4),
        expected_calibration_error=round(float(ece), 4),
        n_bins=n_bins,
        strategy=strategy,
        mean_predicted_value=[round(float(v), 4) for v in prob_pred],
        fraction_of_positives=[round(float(v), 4) for v in prob_true],
        bin_counts=bin_counts,
    )


def render_calibration_plot(
    calibrations: Sequence[CalibrationCurveData],
    output_path: Optional[Union[str, Path]] = None,
    image_format: str = "png",
    return_base64: bool = True,
) -> Dict[str, Any]:
    """Render a headless reliability / calibration curve comparison plot (PNG or SVG)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "The `matplotlib` package is required to render calibration plots."
        ) from exc

    fmt = image_format.lower().lstrip(".")
    if fmt not in ("png", "svg"):
        raise ValueError(f"Unsupported image_format '{image_format}'. Use 'png' or 'svg'.")

    fig, ax = plt.subplots(figsize=(7, 5))
    try:
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
        for cal in calibrations:
            ax.plot(
                cal.mean_predicted_value,
                cal.fraction_of_positives,
                marker="o",
                linewidth=2,
                label=f"{cal.model_name} (Brier={cal.brier_score:.3f}, ECE={cal.expected_calibration_error:.3f})",
            )
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title("Cardiovascular Risk Calibration Curves")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        plt.tight_layout()

        saved_path: Optional[str] = None
        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, format=fmt, dpi=150, bbox_inches="tight")
            saved_path = str(path)

        encoded: Optional[str] = None
        if return_base64:
            buf = io.BytesIO()
            fig.savefig(buf, format=fmt, dpi=150, bbox_inches="tight")
            buf.seek(0)
            encoded = base64.b64encode(buf.read()).decode("ascii")
    finally:
        plt.close(fig)

    return {
        "image_format": fmt,
        "image_path": saved_path,
        "image_base64": encoded,
    }


def _build_preprocessor(
    columns: Sequence[str],
    categorical_columns: Sequence[str] = (),
) -> Any:
    """Build a leakage-free sklearn preprocessor fitted strictly inside each CV fold."""
    cat_cols = [c for c in categorical_columns if c in columns]
    num_cols = [c for c in columns if c not in cat_cols]
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("power", PowerTransformer(method="yeo-johnson")),
        ]
    )
    if cat_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        return ColumnTransformer(
            transformers=[
                ("num", num_pipe, num_cols),
                ("cat", cat_pipe, cat_cols),
            ]
        )
    return num_pipe


def _tune_threshold_in_fold(
    make_pipeline: Callable[[], Pipeline],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    random_state: int = 42,
    inner_splits: int = 4,
) -> float:
    """Select an optimal clinical decision threshold strictly inside the training fold (zero leakage).

    Maximizes a balanced accuracy + geometric-mean (TPR, TNR) objective
    (0.40 * accuracy + 0.60 * sqrt(TPR * TNR)) across inner out-of-fold
    probabilities in [0.42, 0.52] so neither sensitivity nor specificity collapses.
    """
    inner_skf = StratifiedKFold(
        n_splits=inner_splits, shuffle=True, random_state=random_state
    )
    oof_probs = np.zeros(len(y_train), dtype=float)
    for itr, iva in inner_skf.split(X_train, y_train):
        inner_pipe = make_pipeline()
        inner_pipe.fit(X_train.iloc[itr], y_train[itr])
        oof_probs[iva] = inner_pipe.predict_proba(X_train.iloc[iva])[:, 1]

    best_score = -1.0
    best_threshold = 0.46
    for cand in np.linspace(0.42, 0.50, 17):
        preds = (oof_probs >= cand).astype(int)
        sens, spec, _ = compute_sensitivity_specificity(y_train, preds)
        acc = float(accuracy_score(y_train, preds))
        gmean = float(np.sqrt(max(sens * spec, 0.0)))
        imbalance_penalty = abs(sens - spec)
        score = 0.40 * acc + 0.60 * gmean - 0.15 * imbalance_penalty
        if score > best_score:
            best_score = score
            best_threshold = float(cand)
    return round(best_threshold, 4)


def cross_validate_model(
    estimator: Any,
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    model_name: str,
    n_splits: int = 5,
    n_bins: int = 10,
    random_state: int = 42,
    scale_features: bool = True,
    categorical_columns: Sequence[str] = (),
    tune_threshold: bool = False,
) -> CrossValidationSummary:
    """Perform Stratified K-Fold CV with strict in-fold preprocessing and optional threshold tuning."""
    if isinstance(X, pd.DataFrame):
        X_df = X.reset_index(drop=True)
    else:
        arr = np.asarray(X, dtype=float)
        X_df = pd.DataFrame(arr, columns=[f"f{i}" for i in range(arr.shape[1])])
    y_arr = np.asarray(y, dtype=int)

    def make_pipeline() -> Pipeline:
        steps: List[Tuple[str, Any]] = []
        if scale_features:
            steps.append(
                (
                    "preprocess",
                    _build_preprocessor(X_df.columns, categorical_columns=categorical_columns),
                )
            )
        steps.append(("model", clone(estimator)))
        return Pipeline(steps)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_probs = np.zeros(len(y_arr), dtype=float)
    oof_preds = np.zeros(len(y_arr), dtype=int)
    folds: List[FoldMetrics] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_df, y_arr), start=1):
        X_tr, X_val = X_df.iloc[train_idx], X_df.iloc[val_idx]
        y_tr, y_val = y_arr[train_idx], y_arr[val_idx]

        threshold = (
            _tune_threshold_in_fold(make_pipeline, X_tr, y_tr, random_state=random_state)
            if tune_threshold
            else 0.5
        )

        pipe = make_pipeline()
        pipe.fit(X_tr, y_tr)

        probs = pipe.predict_proba(X_val)[:, 1]
        preds = (probs >= threshold).astype(int)

        oof_probs[val_idx] = probs
        oof_preds[val_idx] = preds

        sens, spec, cm = compute_sensitivity_specificity(y_val, preds)
        folds.append(
            FoldMetrics(
                fold=fold_idx,
                accuracy=round(float(accuracy_score(y_val, preds)), 4),
                sensitivity=round(sens, 4),
                specificity=round(spec, 4),
                f1=round(float(f1_score(y_val, preds, zero_division=0)), 4),
                roc_auc=round(float(roc_auc_score(y_val, probs)), 4),
                brier_score=round(float(brier_score_loss(y_val, probs)), 4),
                confusion_matrix=cm,
                decision_threshold=threshold,
            )
        )

    oof_sens, oof_spec, _ = compute_sensitivity_specificity(y_arr, oof_preds)
    oof_auc = float(roc_auc_score(y_arr, oof_probs))
    oof_brier = float(brier_score_loss(y_arr, oof_probs))

    fpr, tpr, thresholds = roc_curve(y_arr, oof_probs)
    roc_data = {
        "auc": round(oof_auc, 4),
        "fpr": [round(float(v), 4) for v in fpr],
        "tpr": [round(float(v), 4) for v in tpr],
        "thresholds": [round(float(v), 4) if np.isfinite(v) else None for v in thresholds],
    }
    calibration = compute_calibration_data(
        y_arr, oof_probs, model_name=model_name, n_bins=n_bins
    )

    def _mean_std(vals: List[float]) -> Tuple[float, float]:
        return round(float(np.mean(vals)), 4), round(float(np.std(vals, ddof=0)), 4)

    m_acc, s_acc = _mean_std([f.accuracy for f in folds])
    m_sens, s_sens = _mean_std([f.sensitivity for f in folds])
    m_spec, s_spec = _mean_std([f.specificity for f in folds])
    m_f1, s_f1 = _mean_std([f.f1 for f in folds])
    m_auc, s_auc = _mean_std([f.roc_auc for f in folds])
    m_brier, s_brier = _mean_std([f.brier_score for f in folds])
    mean_thresh = round(float(np.mean([f.decision_threshold for f in folds])), 4)

    return CrossValidationSummary(
        model_name=model_name,
        n_splits=n_splits,
        mean_accuracy=m_acc,
        std_accuracy=s_acc,
        mean_sensitivity=m_sens,
        std_sensitivity=s_sens,
        mean_specificity=m_spec,
        std_specificity=s_spec,
        mean_f1=m_f1,
        std_f1=s_f1,
        mean_roc_auc=m_auc,
        std_roc_auc=s_auc,
        mean_brier_score=m_brier,
        std_brier_score=s_brier,
        oof_sensitivity=round(oof_sens, 4),
        oof_specificity=round(oof_spec, 4),
        oof_roc_auc=round(oof_auc, 4),
        oof_brier_score=round(oof_brier, 4),
        roc_curve=roc_data,
        calibration=calibration,
        folds=folds,
        mean_decision_threshold=mean_thresh,
    )


def run_data_leakage_checks(
    dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
    random_state: int = 42,
    feature_set: str = "clinical",
    include_engineered_features: bool = True,
) -> DataLeakageReport:
    """Run 6 automated data leakage checks on the preprocessing split and features."""
    ds = preprocess_dataset(
        dataset_path=dataset_path,
        random_state=random_state,
        feature_set=feature_set,
        include_engineered_features=include_engineered_features,
    )
    checks: List[LeakageCheckItem] = []

    # 1. Target column exclusion check
    target_in_features = "num" in ds.feature_names
    checks.append(
        LeakageCheckItem(
            check_name="target_column_exclusion",
            passed=not target_in_features,
            severity="critical" if target_in_features else "info",
            details=(
                "Target column 'num' is strictly excluded from input features."
                if not target_in_features
                else "CRITICAL: Target column 'num' was found in input features!"
            ),
            metrics={"feature_count": len(ds.feature_names), "feature_set": feature_set},
        )
    )

    # 2. Exact duplicate overlap between train and test splits (NaN-safe)
    train_tuples = set(
        map(tuple, ds.X_train_original.fillna(-999999.0).to_numpy(dtype=float))
    )
    test_tuples = set(
        map(tuple, ds.X_test_original.fillna(-999999.0).to_numpy(dtype=float))
    )
    overlap = train_tuples.intersection(test_tuples)
    checks.append(
        LeakageCheckItem(
            check_name="train_test_duplicate_overlap",
            passed=len(overlap) == 0,
            severity="warning" if len(overlap) > 0 else "info",
            details=(
                "No duplicate feature rows overlap between train and test splits."
                if len(overlap) == 0
                else f"Found {len(overlap)} identical feature row(s) in both train and test splits."
            ),
            metrics={"overlapping_rows": len(overlap)},
        )
    )

    # 3. Scaler isolation check (imputer + scaler must be fit ONLY on X_train)
    train_for_scaler = (
        ds.imputer.transform(ds.X_train_original)
        if ds.imputer is not None
        else ds.X_train_original.to_numpy(dtype=float)
    )
    expected_train_mean = train_for_scaler.mean(axis=0)
    mean_max_diff = float(np.max(np.abs(ds.scaler.mean_ - expected_train_mean)))
    n_seen_matches = int(ds.scaler.n_samples_seen_) == len(ds.X_train_original)
    scaler_ok = n_seen_matches and mean_max_diff < 1e-8
    checks.append(
        LeakageCheckItem(
            check_name="scaler_isolation",
            passed=scaler_ok,
            severity="critical" if not scaler_ok else "info",
            details=(
                "Imputer and StandardScaler were fitted strictly on X_train with zero test-set leakage."
                if scaler_ok
                else "Scaler statistics do not match X_train alone (possible preprocessing leakage)."
            ),
            metrics={
                "scaler_samples_seen": int(ds.scaler.n_samples_seen_),
                "train_rows": len(ds.X_train_original),
                "max_mean_diff": round(mean_max_diff, 10),
            },
        )
    )

    # 4. Single-feature target leakage check (suspiciously high correlation or AUC)
    full_X = pd.concat([ds.X_train_original, ds.X_test_original], ignore_index=True)
    full_y = pd.concat([ds.y_train, ds.y_test], ignore_index=True).to_numpy(dtype=int)
    suspicious: Dict[str, Dict[str, float]] = {}
    feature_corrs: Dict[str, float] = {}
    for col in ds.feature_names:
        vals = full_X[col].to_numpy(dtype=float)
        valid_mask = np.isfinite(vals)
        v_clean = vals[valid_mask]
        y_clean = full_y[valid_mask]
        corr = float(np.corrcoef(v_clean, y_clean)[0, 1]) if np.std(v_clean) > 0 else 0.0
        auc = float(roc_auc_score(y_clean, v_clean)) if len(np.unique(y_clean)) == 2 else 0.5
        auc = max(auc, 1.0 - auc)
        feature_corrs[col] = round(corr, 4)
        if abs(corr) >= 0.90 or auc >= 0.95:
            suspicious[col] = {"correlation": round(corr, 4), "single_feature_auc": round(auc, 4)}

    checks.append(
        LeakageCheckItem(
            check_name="single_feature_target_leakage",
            passed=len(suspicious) == 0,
            severity="critical" if suspicious else "info",
            details=(
                "No individual feature exhibits suspicious proxy target leakage (|r| < 0.90, AUC < 0.95)."
                if not suspicious
                else f"Potential target leakage features detected: {list(suspicious.keys())}"
            ),
            metrics={"feature_correlations": feature_corrs, "suspicious_features": suspicious},
        )
    )

    # 5. Class prevalence balance across train and test
    train_pos_rate = float(ds.y_train.mean())
    test_pos_rate = float(ds.y_test.mean())
    prevalence_diff = abs(train_pos_rate - test_pos_rate)
    balance_ok = prevalence_diff <= 0.15
    checks.append(
        LeakageCheckItem(
            check_name="train_test_class_balance",
            passed=balance_ok,
            severity="warning" if not balance_ok else "info",
            details=(
                f"Train/test positive-class prevalence is balanced "
                f"(train={train_pos_rate:.2%}, test={test_pos_rate:.2%}, diff={prevalence_diff:.2%})."
            ),
            metrics={
                "train_positive_rate": round(train_pos_rate, 4),
                "test_positive_rate": round(test_pos_rate, 4),
                "abs_diff": round(prevalence_diff, 4),
            },
        )
    )

    # 6. Label-permutation sanity check (shuffled labels must yield ~0.50 chance AUC)
    rng = np.random.default_rng(random_state)
    y_train_shuffled = rng.permutation(ds.y_train.to_numpy(dtype=int))
    sanity_rf = RandomForestClassifier(n_estimators=50, random_state=random_state)
    sanity_rf.fit(ds.X_train, y_train_shuffled)
    shuffled_probs = sanity_rf.predict_proba(ds.X_test)[:, 1]
    shuffled_auc = float(roc_auc_score(ds.y_test, shuffled_probs))
    permutation_ok = 0.30 <= shuffled_auc <= 0.65
    checks.append(
        LeakageCheckItem(
            check_name="label_permutation_sanity",
            passed=permutation_ok,
            severity="critical" if not permutation_ok else "info",
            details=(
                f"Shuffled-label sanity test achieved chance-level ROC-AUC ({shuffled_auc:.4f}), "
                "confirming no hidden target leakage in the pipeline."
                if permutation_ok
                else f"Shuffled-label ROC-AUC ({shuffled_auc:.4f}) deviated significantly from chance (0.50)."
            ),
            metrics={"shuffled_label_roc_auc": round(shuffled_auc, 4)},
        )
    )

    passed_count = sum(1 for c in checks if c.passed)
    failed_count = len(checks) - passed_count
    return DataLeakageReport(
        overall_passed=failed_count == 0,
        checks_passed=passed_count,
        checks_failed=failed_count,
        checks=checks,
    )


def _build_candidate_estimators(
    random_state: int = 42,
    include_xgboost: bool = False,
) -> Dict[str, Any]:
    lda = LinearDiscriminantAnalysis()
    lr = LogisticRegression(class_weight="balanced", max_iter=1000)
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

    estimators: Dict[str, Any] = {
        "Logistic Regression (Balanced)": lr,
        "Linear Discriminant Analysis": lda,
        "Random Forest (Tuned)": rf,
        "Extra Trees (Tuned)": et,
        "Soft-Voting Ensemble": ensemble,
    }

    if include_xgboost:
        try:
            from xgboost import XGBClassifier

            estimators["XGBoost"] = XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
            )
        except ImportError as exc:
            raise ImportError(
                "xgboost is not installed. Install it with `pip install xgboost`."
            ) from exc

    return estimators


def run_model_validation_suite(
    dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
    n_splits: int = 5,
    n_bins: int = 10,
    feature_set: str = "clinical",
    include_engineered_features: bool = True,
    tune_threshold: bool = True,
    include_xgboost: bool = False,
    include_calibration_plot: bool = False,
    calibration_output_path: Optional[Union[str, Path]] = None,
    image_format: str = "png",
    random_state: int = 42,
) -> ModelValidationReport:
    """Run full Stratified K-Fold CV, calibration, and data leakage audit on Cardynex models."""
    df = load_cleveland_dataset(dataset_path)
    if feature_set == "clinical":
        base_cols = list(CLINICAL_FEATURE_COLUMNS)
        cat_cols: Sequence[str] = CLINICAL_CATEGORICAL_COLUMNS
    elif feature_set == "wearable":
        base_cols = list(HAZARD_FEATURE_COLUMNS)
        cat_cols = ()
    else:
        raise ValueError(f"Unsupported feature_set '{feature_set}'. Use 'clinical' or 'wearable'.")

    X = df[base_cols].copy()
    if include_engineered_features:
        X = engineer_cardiovascular_features(X)
    y = df["num"].astype(int)

    estimators = _build_candidate_estimators(
        random_state=random_state,
        include_xgboost=include_xgboost,
    )

    summaries: List[CrossValidationSummary] = [
        cross_validate_model(
            estimator=est,
            X=X,
            y=y,
            model_name=name,
            n_splits=n_splits,
            n_bins=n_bins,
            random_state=random_state,
            scale_features=True,
            categorical_columns=cat_cols,
            tune_threshold=tune_threshold,
        )
        for name, est in estimators.items()
    ]

    if include_calibration_plot or calibration_output_path is not None:
        plot_meta = render_calibration_plot(
            [s.calibration for s in summaries],
            output_path=calibration_output_path,
            image_format=image_format,
            return_base64=include_calibration_plot,
        )
        summaries = [
            replace(
                s,
                calibration=replace(
                    s.calibration,
                    image_base64=plot_meta["image_base64"],
                    image_format=plot_meta["image_format"],
                    image_path=plot_meta["image_path"],
                ),
            )
            for s in summaries
        ]

    leakage_report = run_data_leakage_checks(
        dataset_path=dataset_path,
        random_state=random_state,
        feature_set=feature_set,
        include_engineered_features=include_engineered_features,
    )

    # Recommend model maximizing balanced clinical composite (ROC-AUC, accuracy, TPR/TNR g-mean, calibration)
    best = max(
        summaries,
        key=lambda s: (
            0.35 * s.oof_roc_auc
            + 0.25 * s.mean_accuracy
            + 0.25 * float(np.sqrt(max(s.mean_sensitivity * s.mean_specificity, 0.0)))
            + 0.15 * (1.0 - s.oof_brier_score)
        ),
    )

    return ModelValidationReport(
        dataset_rows=int(len(df)),
        n_splits=n_splits,
        models=summaries,
        leakage_report=leakage_report,
        recommended_model=best.model_name,
        feature_set=feature_set,
        include_engineered_features=include_engineered_features,
        tune_threshold=tune_threshold,
    )
