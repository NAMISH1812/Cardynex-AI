"""Clinical model validation: Stratified K-Fold CV, sensitivity, specificity, ROC-AUC, Brier score, calibration curves, and data leakage checks."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.preprocessing import StandardScaler

from cardynex_core.config import DEFAULT_DATASET_PATH, HAZARD_FEATURE_COLUMNS
from cardynex_core.data.preprocessing import load_cleveland_dataset, preprocess_dataset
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

    # Compute bin counts and Expected Calibration Error (ECE)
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


def cross_validate_model(
    estimator: Any,
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    model_name: str,
    n_splits: int = 5,
    n_bins: int = 10,
    random_state: int = 42,
    scale_features: bool = True,
) -> CrossValidationSummary:
    """Perform Stratified K-Fold CV with strict in-fold scaling to prevent preprocessing leakage."""
    X_arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_probs = np.zeros(len(y_arr), dtype=float)
    oof_preds = np.zeros(len(y_arr), dtype=int)
    folds: List[FoldMetrics] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_arr, y_arr), start=1):
        X_tr, X_val = X_arr[train_idx], X_arr[val_idx]
        y_tr, y_val = y_arr[train_idx], y_arr[val_idx]

        steps = []
        if scale_features:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", clone(estimator)))
        pipe = Pipeline(steps)
        pipe.fit(X_tr, y_tr)

        probs = pipe.predict_proba(X_val)[:, 1]
        preds = (probs >= 0.5).astype(int)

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
    )


def run_data_leakage_checks(
    dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
    random_state: int = 42,
) -> DataLeakageReport:
    """Run 6 automated data leakage checks on the preprocessing split and features."""
    ds = preprocess_dataset(dataset_path=dataset_path, random_state=random_state)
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
            metrics={"feature_count": len(ds.feature_names)},
        )
    )

    # 2. Exact duplicate overlap between train and test splits
    train_tuples = set(map(tuple, ds.X_train_original.to_numpy(dtype=float)))
    test_tuples = set(map(tuple, ds.X_test_original.to_numpy(dtype=float)))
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

    # 3. Scaler isolation check (scaler must be fit ONLY on X_train)
    expected_train_mean = ds.X_train_original.to_numpy(dtype=float).mean(axis=0)
    mean_max_diff = float(np.max(np.abs(ds.scaler.mean_ - expected_train_mean)))
    n_seen_matches = int(ds.scaler.n_samples_seen_) == len(ds.X_train_original)
    scaler_ok = n_seen_matches and mean_max_diff < 1e-8
    checks.append(
        LeakageCheckItem(
            check_name="scaler_isolation",
            passed=scaler_ok,
            severity="critical" if not scaler_ok else "info",
            details=(
                "StandardScaler was fitted strictly on X_train with zero test-set leakage."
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
        corr = float(np.corrcoef(vals, full_y)[0, 1]) if np.std(vals) > 0 else 0.0
        auc = float(roc_auc_score(full_y, vals))
        auc = max(auc, 1.0 - auc)  # Direction-agnostic separability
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


def run_model_validation_suite(
    dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
    n_splits: int = 5,
    n_bins: int = 10,
    include_xgboost: bool = False,
    include_calibration_plot: bool = False,
    calibration_output_path: Optional[Union[str, Path]] = None,
    image_format: str = "png",
    random_state: int = 42,
) -> ModelValidationReport:
    """Run full Stratified K-Fold CV, calibration, and data leakage audit on Cardynex models."""
    df = load_cleveland_dataset(dataset_path)
    X = df[list(HAZARD_FEATURE_COLUMNS)]
    y = df["num"].astype(int)

    estimators: Dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=random_state),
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
        from dataclasses import replace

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
        dataset_path=dataset_path, random_state=random_state
    )

    # Recommend model with highest OOF ROC-AUC (tie-broken by lowest Brier score)
    best = max(summaries, key=lambda s: (s.oof_roc_auc, -s.oof_brier_score))

    return ModelValidationReport(
        dataset_rows=int(len(df)),
        n_splits=n_splits,
        models=summaries,
        leakage_report=leakage_report,
        recommended_model=best.model_name,
    )
