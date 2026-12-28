#!/usr/bin/env python3
"""Build the pure text-only, zero-dependency Agensi skill in `agensi_skill_text/`.

Reads the existing trained Platt-calibrated models (`models/wearable_logistic_regression.pkl`
and `models/clinical_soft_voting_ensemble.pkl`) and `dataset/processed.combined.data`
read-only, exports human-readable numerical parameters and tree structures (NO Base64,
NO binary files, NO Decision Random Forest, NO automated medical action recommendations),
generates 5 completely independent stdlib-only Python scripts, and packages
`agensi_skill_text/dist/cardynex-agensi-text-skill.zip` using ZIP DEFLATE-9.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

SKILL_DIR = Path(__file__).resolve().parent
REPO_ROOT = SKILL_DIR.parent
SCRIPTS_DIR = SKILL_DIR / "scripts"
SAMPLES_DIR = SKILL_DIR / "samples"
DIST_DIR = SKILL_DIR / "dist"
ZIP_PATH = DIST_DIR / "cardynex-agensi-text-skill.zip"
MANIFEST_PATH = DIST_DIR / "manifest.json"

HAZARD_COLS = ["age", "sex", "trestbps", "chol", "thalach", "exang", "oldpeak"]
CLINICAL_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]


def _export_tree(tree: Any, is_reg: bool = False) -> Dict[str, Any]:
    t = tree.tree_
    feats = [int(f) for f in t.feature]
    thresh = [round(float(th), 6) if f >= 0 else 0 for f, th in zip(feats, t.threshold)]
    left = [int(c) for c in t.children_left]
    right = [int(c) for c in t.children_right]
    vals: List[Any] = []
    for i, f in enumerate(feats):
        if f < 0:
            v = t.value[i][0]
            if is_reg:
                vals.append(round(float(v[0]), 6))
            else:
                s = float(np.sum(v))
                vals.append(round(float(v[1] / s) if s > 0 else 0.5, 6))
        else:
            vals.append(0)
    return {"f": feats, "t": thresh, "l": left, "r": right, "v": vals}


def extract_wearable_lr_params() -> List[Dict[str, Any]]:
    mdl = joblib.load(REPO_ROOT / "models" / "wearable_logistic_regression.pkl")
    folds: List[Dict[str, Any]] = []
    for cc in mdl.calibrated_classifiers_:
        pipe = cc.estimator
        cal = cc.calibrators[0]
        imp = pipe.named_steps["imputer"]
        pwr = pipe.named_steps["power"]
        lr = pipe.named_steps["model"]
        folds.append(
            {
                "imp": [round(float(v), 8) for v in imp.statistics_],
                "lam": [round(float(v), 8) for v in pwr.lambdas_],
                "mu": [round(float(v), 8) for v in pwr._scaler.mean_],
                "sd": [round(float(v), 8) for v in pwr._scaler.scale_],
                "w": [round(float(v), 8) for v in lr.coef_[0]],
                "b": round(float(lr.intercept_[0]), 8),
                "a": round(float(cal.a_), 8),
                "pb": round(float(cal.b_), 8),
            }
        )
    return folds


def extract_clinical_ensemble_params() -> List[Dict[str, Any]]:
    mdl = joblib.load(REPO_ROOT / "models" / "clinical_soft_voting_ensemble.pkl")
    folds: List[Dict[str, Any]] = []
    for cc in mdl.calibrated_classifiers_:
        pipe = cc.estimator
        cal = cc.calibrators[0]
        ct = pipe.named_steps["preprocess"]
        num_cols = list(ct.transformers_[0][2])
        cat_cols = list(ct.transformers_[1][2])
        num_pipe = ct.named_transformers_["num"]
        cat_pipe = ct.named_transformers_["cat"]
        em = dict(pipe.named_steps["model"].named_estimators_)
        gb_init = float(
            em["gb"]._raw_predict_init(np.zeros((1, len(em["lr"].coef_[0]))))[0, 0]
        )
        folds.append(
            {
                "nc": num_cols,
                "cc": cat_cols,
                "ni": [round(float(v), 6) for v in num_pipe.named_steps["imputer"].statistics_],
                "lam": [round(float(v), 6) for v in num_pipe.named_steps["power"].lambdas_],
                "mu": [round(float(v), 6) for v in num_pipe.named_steps["power"]._scaler.mean_],
                "sd": [round(float(v), 6) for v in num_pipe.named_steps["power"]._scaler.scale_],
                "ci": [round(float(v), 6) for v in cat_pipe.named_steps["imputer"].statistics_],
                "cats": [
                    [round(float(c), 6) for c in cats]
                    for cats in cat_pipe.named_steps["ohe"].categories_
                ],
                "lr": {
                    "w": [round(float(v), 6) for v in em["lr"].coef_[0]],
                    "b": round(float(em["lr"].intercept_[0]), 6),
                },
                "lda": {
                    "w": [round(float(v), 6) for v in em["lda"].coef_[0]],
                    "b": round(float(em["lda"].intercept_[0]), 6),
                },
                "rf": [_export_tree(t, False) for t in em["rf"].estimators_],
                "et": [_export_tree(t, False) for t in em["et"].estimators_],
                "gb": {
                    "init": round(gb_init, 6),
                    "lr": round(float(em["gb"].learning_rate), 6),
                    "t": [_export_tree(t[0], True) for t in em["gb"].estimators_],
                },
                "a": round(float(cal.a_), 6),
                "pb": round(float(cal.b_), 6),
            }
        )
    return folds


def extract_background_samples() -> Dict[str, List[List[float]]]:
    from cardynex_core.data.preprocessing import load_cleveland_dataset

    df = load_cleveland_dataset(REPO_ROOT / "dataset" / "processed.combined.data", dropna=False)

    w_df = df[HAZARD_COLS].copy()
    for col in HAZARD_COLS:
        w_df[col] = pd.to_numeric(w_df[col], errors="coerce").fillna(w_df[col].median())
    w_bg = [[round(float(v), 3) for v in r] for r in w_df.sample(n=25, random_state=42).to_numpy()]

    c_df = df[CLINICAL_COLS].copy()
    cat_set = {"cp", "restecg", "slope", "thal"}
    for col in CLINICAL_COLS:
        c_df[col] = pd.to_numeric(c_df[col], errors="coerce")
        fill = c_df[col].mode().iloc[0] if col in cat_set else c_df[col].median()
        c_df[col] = c_df[col].fillna(fill)
    c_bg = [[round(float(v), 3) for v in r] for r in c_df.sample(n=15, random_state=42).to_numpy()]

    return {"wearable": w_bg, "clinical": c_bg}


# ---------------------------------------------------------------------------
# Script Templates (100% self-contained, stdlib-only, NO sibling imports,
# NO Decision Random Forest, NO automated medical action recommendations)
# ---------------------------------------------------------------------------

SHARED_IO_AND_MATH = '''
def _is_missing_num(val):
    if val is None or isinstance(val, bool):
        return True
    try:
        num = float(val)
    except (TypeError, ValueError):
        return True
    return not math.isfinite(num)


def _yj_transform(x, lmbda):
    if x >= 0.0:
        if abs(lmbda) < 1e-12:
            return math.log1p(x)
        return ((x + 1.0) ** lmbda - 1.0) / lmbda
    if abs(lmbda - 2.0) < 1e-12:
        return -math.log1p(-x)
    return -((1.0 - x) ** (2.0 - lmbda) - 1.0) / (2.0 - lmbda)


def _sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _load_json_input(args):
    if getattr(args, "input_json", None):
        return json.loads(args.input_json)
    if getattr(args, "input_file", None):
        with open(args.input_file, "r", encoding="utf-8") as fh:
            return json.load(fh)
    if not sys.stdin.isatty():
        raw = sys.stdin.read().strip()
        if raw:
            return json.loads(raw)
    raise ValueError("Provide JSON input via --input-json, --input-file, or stdin.")
'''

WEARABLE_HELPERS = '''
WEARABLE_ALIASES = {
    "age": ("age",),
    "sex": ("sex",),
    "trestbps": ("trestbps", "blood_pressure", "bp", "resting_bp"),
    "chol": ("chol", "cholesterol"),
    "thalach": ("thalach", "heart_rate", "hr", "max_heart_rate"),
    "exang": ("exang", "exercise_angina"),
    "oldpeak": ("oldpeak", "st_depression"),
}
WEARABLE_ORDER = ("age", "sex", "trestbps", "chol", "thalach", "exang", "oldpeak")


def validate_wearable_record(payload):
    if not isinstance(payload, dict):
        raise ValueError("Input must be a JSON object.")
    resolved = {}
    missing = []
    for key in WEARABLE_ORDER:
        found = False
        val = None
        for alias in WEARABLE_ALIASES[key]:
            if alias in payload:
                val = payload[alias]
                found = True
                break
        if not found or _is_missing_num(val):
            missing.append(key)
        else:
            resolved[key] = float(val)
    if missing:
        raise ValueError(f"Missing or non-finite required wearable features: {', '.join(missing)}")
    if resolved["age"] <= 0 or resolved["age"] > 130:
        raise ValueError(f"age must be in (0, 130], got {resolved['age']}")
    if resolved["sex"] not in (0.0, 1.0):
        raise ValueError(f"sex must be 0 or 1, got {resolved['sex']}")
    if resolved["trestbps"] <= 0:
        raise ValueError(f"blood_pressure/trestbps must be positive, got {resolved['trestbps']}")
    if resolved["chol"] <= 0:
        raise ValueError(f"cholesterol/chol must be positive, got {resolved['chol']}")
    if resolved["thalach"] <= 0:
        raise ValueError(f"heart_rate/thalach must be positive, got {resolved['thalach']}")
    if resolved["exang"] not in (0.0, 1.0):
        raise ValueError(f"exang must be 0 or 1, got {resolved['exang']}")
    if resolved["oldpeak"] < 0:
        raise ValueError(f"oldpeak must be non-negative, got {resolved['oldpeak']}")
    return [resolved[k] for k in WEARABLE_ORDER], resolved


def predict_wearable_proba(row_7):
    probs = []
    age, sex, bp, chol, hr, exang, oldpeak = [float(v) for v in row_7]
    x11 = [
        age, sex, bp, chol, hr, exang, oldpeak,
        hr / max(220.0 - age, 1.0),
        (hr * bp) / 1000.0,
        oldpeak * exang,
        age * oldpeak,
    ]
    for f in WEARABLE_LR_FOLDS:
        xs = [(_yj_transform(x11[i], f["lam"][i]) - f["mu"][i]) / f["sd"][i] for i in range(11)]
        dec = f["b"] + sum(f["w"][i] * xs[i] for i in range(11))
        probs.append(_sigmoid(-(f["a"] * dec + f["pb"])))
    return sum(probs) / len(probs), probs
'''

CLINICAL_HELPERS = '''
CLINICAL_ALIASES = {
    "age": ("age",),
    "sex": ("sex",),
    "cp": ("cp",),
    "trestbps": ("trestbps", "blood_pressure", "bp", "resting_bp"),
    "chol": ("chol", "cholesterol"),
    "fbs": ("fbs",),
    "restecg": ("restecg",),
    "thalach": ("thalach", "heart_rate", "hr", "max_heart_rate"),
    "exang": ("exang", "exercise_angina"),
    "oldpeak": ("oldpeak", "st_depression"),
    "slope": ("slope",),
    "ca": ("ca",),
    "thal": ("thal",),
}
CLINICAL_ORDER = (
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal",
)


def _eval_tree(td, x):
    node = 0
    f = td["f"]
    th = td["t"]
    l = td["l"]
    r = td["r"]
    while f[node] >= 0:
        if x[f[node]] <= th[node]:
            node = l[node]
        else:
            node = r[node]
    return td["v"][node]


def validate_clinical_record(payload):
    if not isinstance(payload, dict):
        raise ValueError("Input must be a JSON object.")
    resolved = {}
    missing = []
    for key in CLINICAL_ORDER:
        found = False
        val = None
        for alias in CLINICAL_ALIASES[key]:
            if alias in payload:
                val = payload[alias]
                found = True
                break
        if not found or _is_missing_num(val):
            missing.append(key)
        else:
            resolved[key] = float(val)
    if missing:
        raise ValueError(f"Missing or non-finite required clinical features: {', '.join(missing)}")
    if resolved["age"] <= 0 or resolved["age"] > 130:
        raise ValueError(f"age must be in (0, 130], got {resolved['age']}")
    if resolved["sex"] not in (0.0, 1.0):
        raise ValueError(f"sex must be 0 or 1, got {resolved['sex']}")
    if resolved["cp"] not in (1.0, 2.0, 3.0, 4.0):
        raise ValueError(f"cp must be in {{1, 2, 3, 4}}, got {resolved['cp']}")
    if resolved["trestbps"] <= 0:
        raise ValueError(f"blood_pressure/trestbps must be positive, got {resolved['trestbps']}")
    if resolved["chol"] <= 0:
        raise ValueError(f"cholesterol/chol must be positive, got {resolved['chol']}")
    if resolved["fbs"] not in (0.0, 1.0):
        raise ValueError(f"fbs must be 0 or 1, got {resolved['fbs']}")
    if resolved["restecg"] not in (0.0, 1.0, 2.0):
        raise ValueError(f"restecg must be in {{0, 1, 2}}, got {resolved['restecg']}")
    if resolved["thalach"] <= 0:
        raise ValueError(f"heart_rate/thalach must be positive, got {resolved['thalach']}")
    if resolved["exang"] not in (0.0, 1.0):
        raise ValueError(f"exang must be 0 or 1, got {resolved['exang']}")
    if resolved["oldpeak"] < 0:
        raise ValueError(f"oldpeak must be non-negative, got {resolved['oldpeak']}")
    if resolved["slope"] not in (1.0, 2.0, 3.0):
        raise ValueError(f"slope must be in {{1, 2, 3}}, got {resolved['slope']}")
    if resolved["ca"] not in (0.0, 1.0, 2.0, 3.0):
        raise ValueError(f"ca must be in {{0, 1, 2, 3}}, got {resolved['ca']}")
    if resolved["thal"] not in (3.0, 6.0, 7.0):
        raise ValueError(f"thal must be in {{3, 6, 7}}, got {resolved['thal']}")
    return resolved


def predict_clinical_proba(record_dict):
    d = dict(record_dict)
    age = float(d["age"])
    bp = float(d["trestbps"])
    hr = float(d["thalach"])
    exang = float(d["exang"])
    oldpeak = float(d["oldpeak"])
    d["hr_reserve_ratio"] = hr / max(220.0 - age, 1.0)
    d["rate_pressure_product"] = (hr * bp) / 1000.0
    d["oldpeak_x_exang"] = oldpeak * exang
    d["age_x_oldpeak"] = age * oldpeak

    fold_probs = []
    for f in CLINICAL_ENSEMBLE_FOLDS:
        xn = []
        for i, col in enumerate(f["nc"]):
            v = d.get(col)
            val = f["ni"][i] if _is_missing_num(v) else float(v)
            xn.append((_yj_transform(val, f["lam"][i]) - f["mu"][i]) / f["sd"][i])
        xc = []
        for i, col in enumerate(f["cc"]):
            v = d.get(col)
            val = f["ci"][i] if _is_missing_num(v) else float(v)
            for cat in f["cats"][i]:
                xc.append(1.0 if val == cat else 0.0)
        x = xn + xc

        p_lr = _sigmoid(f["lr"]["b"] + sum(f["lr"]["w"][i] * x[i] for i in range(len(x))))
        p_lda = _sigmoid(f["lda"]["b"] + sum(f["lda"]["w"][i] * x[i] for i in range(len(x))))
        p_rf = sum(_eval_tree(td, x) for td in f["rf"]) / len(f["rf"])
        p_et = sum(_eval_tree(td, x) for td in f["et"]) / len(f["et"])
        gb_raw = f["gb"]["init"] + f["gb"]["lr"] * sum(_eval_tree(td, x) for td in f["gb"]["t"])
        p_gb = _sigmoid(gb_raw)

        p_ens = (p_lr + p_lda + p_rf + p_et + p_gb) / 5.0
        p_clip = min(max(p_ens, 1e-15), 1.0 - 1e-15)
        logit_ens = math.log(p_clip / (1.0 - p_clip))
        fold_probs.append(_sigmoid(-(f["a"] * logit_ens + f["pb"])))
    return sum(fold_probs) / len(fold_probs), fold_probs
'''


def _write_wearable_predict(w_json: str) -> Path:
    code = f'''#!/usr/bin/env python3
"""Standalone text-only Wearable Logistic Regression (Platt-calibrated) predictor.

Zero external dependencies (Python standard library only). No sibling imports.
Excludes Decision Random Forest and automated medical action recommendations.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

WEARABLE_LR_FOLDS = {w_json}
{SHARED_IO_AND_MATH}
{WEARABLE_HELPERS}

def main(argv=None):
    parser = argparse.ArgumentParser(description="Platt-calibrated Wearable Logistic Regression predictor.")
    parser.add_argument("--input-json", help="Inline JSON object with 7 wearable vitals.")
    parser.add_argument("--input-file", help="Path to JSON input file.")
    args = parser.parse_args(argv)
    try:
        payload = _load_json_input(args)
        row_7, resolved = validate_wearable_record(payload)
        prob, fold_probs = predict_wearable_proba(row_7)
        print(json.dumps({{
            "ok": True,
            "model": "Wearable Logistic Regression (Platt-calibrated, 5 folds)",
            "risk_probability": round(prob, 6),
            "predicted_class": int(prob >= 0.5),
            "fold_probabilities": [round(p, 6) for p in fold_probs],
            "inputs": resolved,
            "note": "Risk probability estimate for research/decision-support only; no automated medical action recommendation is generated.",
        }}, indent=2))
        return 0
    except ValueError as exc:
        print(json.dumps({{"ok": False, "error_type": "ValidationError", "message": str(exc)}}, indent=2))
        return 2
    except Exception as exc:
        print(json.dumps({{"ok": False, "error_type": type(exc).__name__, "message": str(exc)}}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''
    out = SCRIPTS_DIR / "wearable_predict.py"
    out.write_text(code, encoding="utf-8")
    return out


def _write_clinical_predict(c_json: str) -> Path:
    code = f'''#!/usr/bin/env python3
"""Standalone text-only Clinical Soft-Voting Ensemble (Platt-calibrated) predictor.

Preserves all 5 Platt folds x 5 internal estimators (LR, LDA, 200 RF, 200 ExtraTrees,
100 GradientBoosting = 2,500 trees). Zero external dependencies (stdlib only).
No sibling imports. Excludes Decision Random Forest and automated medical action recommendations.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

CLINICAL_ENSEMBLE_FOLDS = {c_json}
{SHARED_IO_AND_MATH}
{CLINICAL_HELPERS}

def main(argv=None):
    parser = argparse.ArgumentParser(description="Platt-calibrated Clinical Soft-Voting Ensemble predictor.")
    parser.add_argument("--input-json", help="Inline JSON object with 13 clinical features.")
    parser.add_argument("--input-file", help="Path to JSON input file.")
    args = parser.parse_args(argv)
    try:
        payload = _load_json_input(args)
        resolved = validate_clinical_record(payload)
        prob, fold_probs = predict_clinical_proba(resolved)
        print(json.dumps({{
            "ok": True,
            "model": "Clinical Soft-Voting Ensemble (Platt-calibrated, 5 folds x 5 estimators)",
            "risk_probability": round(prob, 6),
            "predicted_class": int(prob >= 0.5),
            "fold_probabilities": [round(p, 6) for p in fold_probs],
            "inputs": resolved,
            "note": "Risk probability estimate for clinical research/decision-support only; no automated medical action recommendation is generated.",
        }}, indent=2))
        return 0
    except ValueError as exc:
        print(json.dumps({{"ok": False, "error_type": "ValidationError", "message": str(exc)}}, indent=2))
        return 2
    except Exception as exc:
        print(json.dumps({{"ok": False, "error_type": type(exc).__name__, "message": str(exc)}}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''
    out = SCRIPTS_DIR / "clinical_predict.py"
    out.write_text(code, encoding="utf-8")
    return out


def _write_wearable_analytics(w_json: str) -> Path:
    code = f'''#!/usr/bin/env python3
"""Standalone text-only Wearable Analytics script (stdlib only, no sibling imports).

Computes data completeness scores, Platt-calibrated Wearable LR risk probabilities,
rolling averages, daily & ISO weekly trends, trend directions, and Z-score + IQR
statistical anomaly detection. Excludes automated medical action recommendations.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import statistics
import sys

WEARABLE_LR_FOLDS = {w_json}
{SHARED_IO_AND_MATH}
{WEARABLE_HELPERS}

def _parse_ts(val):
    if not isinstance(val, str) or not val.strip():
        return None
    s = val.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f))


def _quality_grade(score):
    if score >= 95.0:
        return "Excellent"
    if score >= 85.0:
        return "Good"
    if score >= 70.0:
        return "Fair"
    return "Poor"


def _linear_slope(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(vals) / n
    num = sum((i - mx) * (v - my) for i, v in enumerate(vals))
    den = sum((i - mx) ** 2 for i in range(n))
    return (num / den) if den > 0 else 0.0


def analyze_wearable_payload(payload):
    rolling_windows = [3, 7]
    z_threshold = 2.0
    iqr_mult = 1.5
    if isinstance(payload, dict):
        rolling_windows = list(payload.get("rolling_windows", [3, 7]))
        z_threshold = float(payload.get("z_threshold", 2.0))
        iqr_mult = float(payload.get("iqr_multiplier", 1.5))
        records = None
        for key in ("records", "data", "readings", "items"):
            if key in payload and isinstance(payload[key], list):
                records = payload[key]
                break
        if records is None:
            records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("Payload must be a JSON array or object with 'records'.")

    total_rows = len(records)
    if total_rows == 0:
        raise ValueError("Wearable payload contains no records.")

    missing_counts = {{k: 0 for k in WEARABLE_ORDER}}
    valid_records = []
    ts_present = any(isinstance(r, dict) and "timestamp" in r for r in records)
    valid_ts_count = 0

    for rec in records:
        if not isinstance(rec, dict):
            for k in WEARABLE_ORDER:
                missing_counts[k] += 1
            continue
        ts_dt = _parse_ts(rec.get("timestamp"))
        if ts_dt is not None:
            valid_ts_count += 1
        row_missing = []
        resolved = {{}}
        for key in WEARABLE_ORDER:
            val = None
            found = False
            for alias in WEARABLE_ALIASES[key]:
                if alias in rec:
                    val = rec[alias]
                    found = True
                    break
            if not found or _is_missing_num(val):
                missing_counts[key] += 1
                row_missing.append(key)
            else:
                resolved[key] = float(val)
        if not row_missing:
            row_7 = [resolved[k] for k in WEARABLE_ORDER]
            prob, _ = predict_wearable_proba(row_7)
            resolved["risk_probability"] = round(prob, 6)
            resolved["predicted_class"] = int(prob >= 0.5)
            resolved["_ts"] = ts_dt
            valid_records.append(resolved)

    valid_rows = len(valid_records)
    if valid_rows == 0:
        raise ValueError("No valid rows remaining after cleaning wearable data.")

    col_scores = {{k: round(((total_rows - missing_counts[k]) / total_rows) * 100.0, 2) for k in WEARABLE_ORDER}}
    total_cells = total_rows * len(WEARABLE_ORDER)
    valid_cells = total_cells - sum(missing_counts.values())
    overall_score = round((valid_cells / total_cells) * 100.0, 2)

    completeness = {{
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "incomplete_rows": total_rows - valid_rows,
        "overall_score": overall_score,
        "row_completeness_rate": round((valid_rows / total_rows) * 100.0, 2),
        "column_scores": col_scores,
        "missing_counts": missing_counts,
        "has_timestamps": ts_present,
        "timestamp_completeness": round((valid_ts_count / total_rows) * 100.0, 2) if ts_present else 0.0,
        "quality_grade": _quality_grade(overall_score),
    }}

    # Resolve timestamps (provided or sequential daily fallback)
    if all(r["_ts"] is not None for r in valid_records):
        valid_records.sort(key=lambda r: r["_ts"])
        ts_source = "provided"
    else:
        end_day = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        for i, r in enumerate(valid_records):
            if r["_ts"] is None:
                r["_ts"] = end_day - timedelta(days=(valid_rows - 1 - i))
        ts_source = "inferred"

    ts_strs = [r["_ts"].isoformat() for r in valid_records]
    metric_cols = {{
        "heart_rate": "thalach",
        "blood_pressure": "trestbps",
        "cholesterol": "chol",
        "risk_probability": "risk_probability",
    }}

    # Rolling averages
    rolling_averages = []
    for win in rolling_windows:
        if win <= 0:
            raise ValueError(f"Rolling window must be positive, got {{win}}")
        for mname, col in metric_cols.items():
            series = [float(r[col]) for r in valid_records]
            rolled = [
                round(sum(series[max(0, i - win + 1):i + 1]) / len(series[max(0, i - win + 1):i + 1]), 4)
                for i in range(len(series))
            ]
            rolling_averages.append({{
                "metric": mname,
                "window": int(win),
                "timestamps": ts_strs,
                "values": rolled,
                "latest_value": rolled[-1],
                "min_value": min(rolled),
                "max_value": max(rolled),
            }})

    # Daily & ISO weekly trends
    def _group_buckets(key_fn):
        buckets = {{}}
        for r in valid_records:
            k = key_fn(r["_ts"])
            buckets.setdefault(k, []).append(r)
        out = []
        for period in sorted(buckets.keys()):
            grp = buckets[period]
            hrs = [g["thalach"] for g in grp]
            bps = [g["trestbps"] for g in grp]
            chols = [g["chol"] for g in grp]
            risks = [g["risk_probability"] for g in grp]
            out.append({{
                "period": period,
                "record_count": len(grp),
                "avg_heart_rate": round(sum(hrs) / len(hrs), 2),
                "max_heart_rate": round(max(hrs), 2),
                "min_heart_rate": round(min(hrs), 2),
                "avg_blood_pressure": round(sum(bps) / len(bps), 2),
                "avg_cholesterol": round(sum(chols) / len(chols), 2),
                "avg_risk_probability": round(sum(risks) / len(risks), 4),
                "max_risk_probability": round(max(risks), 4),
            }})
        return out

    daily_trends = _group_buckets(lambda dt: dt.strftime("%Y-%m-%d"))
    weekly_trends = _group_buckets(lambda dt: f"{{dt.isocalendar().year}}-W{{dt.isocalendar().week:02d}}")

    trend_directions = {{}}
    for mname, col in metric_cols.items():
        vals = [float(r[col]) for r in valid_records]
        slope = _linear_slope(vals)
        std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        thr = max(std * 0.05, 1e-4)
        trend_directions[mname] = "increasing" if slope > thr else ("decreasing" if slope < -thr else "stable")

    # Statistical anomaly detection (Z-score + IQR)
    anomalies = []
    anom_indices = set()
    by_metric = {{}}
    if valid_rows >= 3:
        for mname, col in metric_cols.items():
            vals = [float(r[col]) for r in valid_records]
            mean = sum(vals) / len(vals)
            std = statistics.pstdev(vals)
            s_vals = sorted(vals)
            q1, q3 = _percentile(s_vals, 25), _percentile(s_vals, 75)
            iqr = q3 - q1
            iqr_lo, iqr_hi = q1 - iqr_mult * iqr, q3 + iqr_mult * iqr
            z_lo, z_hi = mean - z_threshold * std, mean + z_threshold * std
            exp_min = round(min(iqr_lo, z_lo) if std > 0 else iqr_lo, 4)
            exp_max = round(max(iqr_hi, z_hi) if std > 0 else iqr_hi, 4)
            for idx, v in enumerate(vals):
                z = ((v - mean) / std) if std > 1e-12 else 0.0
                is_z = abs(z) >= z_threshold
                is_iqr = (iqr > 1e-12) and (v < iqr_lo or v > iqr_hi)
                if not (is_z or is_iqr):
                    continue
                method = "both" if (is_z and is_iqr) else ("z_score" if is_z else "iqr")
                severity = "high" if (abs(z) >= 3.0 or (iqr > 1e-12 and (v < q1 - 2 * iqr_mult * iqr or v > q3 + 2 * iqr_mult * iqr))) else "moderate"
                anomalies.append({{
                    "record_index": idx,
                    "timestamp": ts_strs[idx],
                    "metric": mname,
                    "value": round(v, 4),
                    "z_score": round(z, 4),
                    "method": method,
                    "severity": severity,
                    "direction": "high" if v >= mean else "low",
                    "expected_min": exp_min,
                    "expected_max": exp_max,
                }})
                anom_indices.add(idx)
                by_metric[mname] = by_metric.get(mname, 0) + 1

    risks_all = [r["risk_probability"] for r in valid_records]
    clean_records = []
    for i, r in enumerate(valid_records):
        copy_r = {{k: v for k, v in r.items() if k != "_ts"}}
        copy_r["timestamp"] = ts_strs[i]
        clean_records.append(copy_r)

    return {{
        "completeness": completeness,
        "summary": {{
            "total_records": valid_rows,
            "dropped_rows": total_rows - valid_rows,
            "average_risk": round(sum(risks_all) / len(risks_all), 4),
            "max_risk": round(max(risks_all), 4),
            "min_risk": round(min(risks_all), 4),
        }},
        "rolling_averages": rolling_averages,
        "daily_trends": daily_trends,
        "weekly_trends": weekly_trends,
        "trend_directions": trend_directions,
        "timestamp_source": ts_source,
        "anomalies": {{
            "total_anomalies": len(anomalies),
            "anomalous_record_count": len(anom_indices),
            "anomaly_rate_pct": round((len(anom_indices) / valid_rows) * 100.0, 2),
            "anomalies_by_metric": by_metric,
            "anomalies": anomalies,
        }},
        "records": clean_records,
    }}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Standalone text-only Wearable Analytics & Trends.")
    parser.add_argument("--input-json", help="Inline JSON array or object with 'records'.")
    parser.add_argument("--input-file", help="Path to JSON input file.")
    parser.add_argument("--trends-only", action="store_true", help="Emit only rolling averages and daily/weekly trends.")
    args = parser.parse_args(argv)
    try:
        payload = _load_json_input(args)
        report = analyze_wearable_payload(payload)
        if args.trends_only:
            out = {{
                "timestamp_source": report["timestamp_source"],
                "trend_directions": report["trend_directions"],
                "rolling_averages": report["rolling_averages"],
                "daily_trends": report["daily_trends"],
                "weekly_trends": report["weekly_trends"],
            }}
            print(json.dumps({{"ok": True, "action": "trends", "result": out}}, indent=2))
        else:
            print(json.dumps({{"ok": True, "action": "wearable-analytics", "result": report}}, indent=2))
        return 0
    except ValueError as exc:
        print(json.dumps({{"ok": False, "error_type": "ValidationError", "message": str(exc)}}, indent=2))
        return 2
    except Exception as exc:
        print(json.dumps({{"ok": False, "error_type": type(exc).__name__, "message": str(exc)}}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''
    out = SCRIPTS_DIR / "wearable_analytics.py"
    out.write_text(code, encoding="utf-8")
    return out


def _write_shap_explain(w_json: str, c_json: str, w_bg_json: str, c_bg_json: str) -> Path:
    code = f'''#!/usr/bin/env python3
"""Standalone text-only Dual-Model SHAP Explainability script (stdlib only, no sibling imports).

Supports BOTH production models independently:
- `--mode wearable`: Exact Shapley values (2^7 = 128 coalitions over 25 background rows)
  for the Platt-calibrated Wearable Logistic Regression.
- `--mode clinical`: Antithetic Permutation Shapley values (paired forward/reverse
  permutations over 15 background rows, strictly additive) for the Platt-calibrated
  Clinical Soft-Voting Ensemble (all 5 folds x 5 internal estimators).

Outputs structured JSON feature contributions, cumulative waterfall steps, ASCII
waterfall text, and optional inline SVG waterfall markup.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys

WEARABLE_LR_FOLDS = {w_json}
CLINICAL_ENSEMBLE_FOLDS = {c_json}
WEARABLE_BG = {w_bg_json}
CLINICAL_BG = {c_bg_json}

DISPLAY_NAMES = {{
    "age": "Age (years)",
    "sex": "Sex (1=Male, 0=Female)",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure (mmHg)",
    "chol": "Serum Cholesterol (mg/dL)",
    "fbs": "Fasting Blood Sugar (>120 mg/dL)",
    "restecg": "Resting ECG",
    "thalach": "Heart Rate (bpm)",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression (Oldpeak)",
    "slope": "ST Segment Slope",
    "ca": "Major Vessels (Fluoroscopy)",
    "thal": "Thalassemia Result",
}}
{SHARED_IO_AND_MATH}
{WEARABLE_HELPERS}
{CLINICAL_HELPERS}

def _direction(val, eps=1e-6):
    if val > eps:
        return "increases_risk"
    if val < -eps:
        return "decreases_risk"
    return "neutral"


def _build_explanation(mode, model_name, method_name, feature_names, feature_values, pred_prob, base_val, shap_vals, include_svg=False):
    total_abs = sum(abs(v) for v in shap_vals)
    contribs = []
    for fname, fval, sval in zip(feature_names, feature_values, shap_vals):
        abs_v = abs(sval)
        contribs.append({{
            "feature": fname,
            "display_name": DISPLAY_NAMES.get(fname, fname),
            "value": round(float(fval), 4),
            "shap_value": round(float(sval), 6),
            "abs_shap_value": round(float(abs_v), 6),
            "direction": _direction(sval),
            "contribution_pct": round((abs_v / total_abs * 100.0) if total_abs > 0 else 0.0, 2),
        }})
    contribs.sort(key=lambda c: c["abs_shap_value"], reverse=True)

    running = base_val
    steps = []
    for c in contribs:
        start = running
        end = running + c["shap_value"]
        steps.append({{
            "feature": c["feature"],
            "display_name": c["display_name"],
            "feature_value": c["value"],
            "shap_value": c["shap_value"],
            "cumulative_start": round(start, 6),
            "cumulative_end": round(end, 6),
            "direction": c["direction"],
        }})
        running = end

    top_risk = [c for c in contribs if c["direction"] == "increases_risk"]
    top_prot = [c for c in contribs if c["direction"] == "decreases_risk"]

    ascii_lines = [f"Base value: {{base_val:.4f}}"]
    for s in steps:
        bar_len = max(1, int(round(abs(s["shap_value"]) * 40)))
        bar = ("+" if s["shap_value"] >= 0 else "-") * bar_len
        ascii_lines.append(
            f"  {{s['display_name']:32s}} = {{s['feature_value']:6g}} | {{s['shap_value']:+.4f}} {{bar}} -> {{s['cumulative_end']:.4f}}"
        )
    ascii_lines.append(f"Predicted probability: {{pred_prob:.4f}}")

    waterfall = {{
        "base_value": round(base_val, 6),
        "final_value": round(running, 6),
        "steps": steps,
        "ascii": "\\n".join(ascii_lines),
    }}

    if include_svg:
        h = 60 + len(steps) * 28
        svg_rows = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="680" height="{{h}}" font-family="sans-serif" font-size="11">',
            f'<rect width="100%" height="100%" fill="#ffffff"/>',
            f'<text x="14" y="22" font-weight="bold" font-size="13" fill="#0f172a">SHAP Waterfall ({{mode.title()}}) — Base {{base_val:.3f}} → Pred {{pred_prob:.3f}}</text>',
        ]
        max_abs = max((abs(s["shap_value"]) for s in steps), default=0.1) or 0.1
        mid_x = 390
        for idx, s in enumerate(steps):
            y = 44 + idx * 26
            w_px = int((abs(s["shap_value"]) / max_abs) * 200)
            color = "#dc2626" if s["shap_value"] >= 0 else "#0f766e"
            x = mid_x if s["shap_value"] >= 0 else (mid_x - w_px)
            svg_rows.append(f'<text x="14" y="{{y + 12}}" fill="#1e293b">{{s["display_name"]}} ({{s["feature_value"]:g}})</text>')
            svg_rows.append(f'<rect x="{{x}}" y="{{y}}" width="{{max(w_px, 2)}}" height="16" fill="{{color}}" rx="2"/>')
            lbl_x = (mid_x + w_px + 6) if s["shap_value"] >= 0 else (mid_x + 6)
            svg_rows.append(f'<text x="{{lbl_x}}" y="{{y + 12}}" fill="#334155">{{s["shap_value"]:+.4f}}</text>')
        svg_rows.append(f'<line x1="{{mid_x}}" y1="36" x2="{{mid_x}}" y2="{{h - 10}}" stroke="#64748b" stroke-width="1"/>')
        svg_rows.append("</svg>")
        waterfall["svg"] = "\\n".join(svg_rows)

    return {{
        "mode": mode,
        "model": model_name,
        "shap_method": method_name,
        "base_value": round(base_val, 6),
        "predicted_probability": round(pred_prob, 6),
        "shap_sum": round(base_val + sum(shap_vals), 6),
        "additivity_error": round(abs((base_val + sum(shap_vals)) - pred_prob), 8),
        "contributions": contribs,
        "top_risk_factors": top_risk[:3],
        "top_protective_factors": top_prot[:3],
        "waterfall": waterfall,
    }}


def explain_wearable_exact(row_7, include_svg=False):
    n = len(row_7)
    cache = {{}}
    for mask in range(1 << n):
        tot = 0.0
        for b in WEARABLE_BG:
            merged = [row_7[i] if (mask & (1 << i)) else b[i] for i in range(n)]
            p, _ = predict_wearable_proba(merged)
            tot += p
        cache[mask] = tot / len(WEARABLE_BG)

    fact = [math.factorial(k) for k in range(n + 1)]
    shap_vals = [0.0] * n
    for i in range(n):
        bit = 1 << i
        for mask in range(1 << n):
            if mask & bit:
                continue
            s = bin(mask).count("1")
            weight = (fact[s] * fact[n - s - 1]) / fact[n]
            shap_vals[i] += weight * (cache[mask | bit] - cache[mask])

    pred_prob, _ = predict_wearable_proba(row_7)
    return _build_explanation(
        mode="wearable",
        model_name="Wearable Logistic Regression (Platt-calibrated, 5 folds)",
        method_name="Exact Shapley (2^7 coalitions, 25 background rows)",
        feature_names=WEARABLE_ORDER,
        feature_values=row_7,
        pred_prob=pred_prob,
        base_val=cache[0],
        shap_vals=shap_vals,
        include_svg=include_svg,
    )


def explain_clinical_permutation(resolved, n_permutations=16, seed=42, include_svg=False):
    x_vec = [resolved[k] for k in CLINICAL_ORDER]
    n = len(CLINICAL_ORDER)

    def _eval_vec(vec):
        rec = dict(zip(CLINICAL_ORDER, vec))
        p, _ = predict_clinical_proba(rec)
        return p

    bg_preds = [_eval_vec(b) for b in CLINICAL_BG]
    base_val = sum(bg_preds) / len(bg_preds)
    pred_prob = _eval_vec(x_vec)

    rng = random.Random(seed)
    accum = [0.0] * n
    total_passes = 0
    for _ in range(n_permutations):
        perm = list(range(n))
        rng.shuffle(perm)
        for order in (perm, list(reversed(perm))):
            total_passes += 1
            for b_idx, bg_row in enumerate(CLINICAL_BG):
                curr = list(bg_row)
                prev_p = bg_preds[b_idx]
                for feat_idx in order:
                    curr[feat_idx] = x_vec[feat_idx]
                    new_p = _eval_vec(curr)
                    accum[feat_idx] += (new_p - prev_p)
                    prev_p = new_p

    denom = total_passes * len(CLINICAL_BG)
    shap_vals = [v / denom for v in accum]
    return _build_explanation(
        mode="clinical",
        model_name="Clinical Soft-Voting Ensemble (Platt-calibrated, 5 folds x 5 estimators)",
        method_name=f"Antithetic Permutation Shapley ({{n_permutations}}x2 passes, {{len(CLINICAL_BG)}} background rows)",
        feature_names=CLINICAL_ORDER,
        feature_values=x_vec,
        pred_prob=pred_prob,
        base_val=base_val,
        shap_vals=shap_vals,
        include_svg=include_svg,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Standalone Dual-Model SHAP Explainability.")
    parser.add_argument("--mode", choices=["wearable", "clinical"], default="wearable")
    parser.add_argument("--input-json", help="Inline JSON patient object.")
    parser.add_argument("--input-file", help="Path to JSON input file.")
    parser.add_argument("--permutations", type=int, default=16, help="Paired permutations for clinical mode.")
    parser.add_argument("--include-svg", action="store_true", help="Include inline SVG waterfall chart in JSON.")
    args = parser.parse_args(argv)
    try:
        payload = _load_json_input(args)
        if args.mode == "wearable":
            row_7, _ = validate_wearable_record(payload)
            result = explain_wearable_exact(row_7, include_svg=args.include_svg)
        else:
            resolved = validate_clinical_record(payload)
            result = explain_clinical_permutation(
                resolved, n_permutations=args.permutations, include_svg=args.include_svg
            )
        print(json.dumps({{"ok": True, "action": "shap-explain", "result": result}}, indent=2))
        return 0
    except ValueError as exc:
        print(json.dumps({{"ok": False, "error_type": "ValidationError", "message": str(exc)}}, indent=2))
        return 2
    except Exception as exc:
        print(json.dumps({{"ok": False, "error_type": type(exc).__name__, "message": str(exc)}}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''
    out = SCRIPTS_DIR / "shap_explain.py"
    out.write_text(code, encoding="utf-8")
    return out


def _write_generate_report() -> Path:
    code = '''#!/usr/bin/env python3
"""Standalone text-only Report Generator (Markdown / HTML / JSON — stdlib only, no sibling imports).

Consumes JSON outputs from `wearable_predict.py`, `clinical_predict.py`,
`wearable_analytics.py`, and/or `shap_explain.py` and produces a clean,
text-only clinical analytics report with transparent model limitations.
Excludes automated medical action recommendations.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
import sys

CLINICAL_LIMITATIONS = [
    "Research & Decision-Support Only: Outputs are statistical risk probability estimates and do not constitute a medical diagnosis or automated medical action recommendation.",
    "Cohort Generalization: Trained on 862 deduplicated patients from four UCI Heart Disease hospital cohorts (Cleveland, Hungarian, Switzerland, VA Long Beach; 54.76% disease prevalence).",
    "Wearable vs. Clinical Mode: Wearable Logistic Regression uses 7 accessible vitals (holdout ROC-AUC 0.8312, ECE 0.0564); Clinical Soft-Voting Ensemble uses 13 clinical workup features (holdout ROC-AUC 0.9035, ECE 0.0602).",
    "Strict Missing-Feature Policy: Predictions are blocked if any required feature is missing, null, NaN, or out of valid clinical bounds.",
]


def _load_json_input(args):
    if args.input_json:
        return json.loads(args.input_json)
    if args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as fh:
            return json.load(fh)
    if not sys.stdin.isatty():
        raw = sys.stdin.read().strip()
        if raw:
            return json.loads(raw)
    raise ValueError("Provide JSON report payload via --input-json, --input-file, or stdin.")


def render_markdown(payload, generated_at):
    title = payload.get("title", "Cardynex AI — Cardiovascular Analytics Report")
    subject = payload.get("patient_id", "N/A")
    lines = [
        f"# {title}",
        "",
        f"- **Subject ID:** `{subject}`",
        f"- **Generated (UTC):** {generated_at}",
        "",
    ]

    pred = payload.get("prediction")
    if isinstance(pred, dict):
        lines.extend([
            "## 1. Cardiovascular Risk Estimate",
            f"- **Model:** {pred.get('model', 'N/A')}",
            f"- **Calibrated Risk Probability:** `{pred.get('risk_probability', 'N/A')}`",
            f"- **Binary Classification (0.50 cutoff):** `{pred.get('predicted_class', 'N/A')}`",
            "",
        ])

    analytics = payload.get("wearable_analytics")
    if isinstance(analytics, dict):
        comp = analytics.get("completeness", {})
        summ = analytics.get("summary", {})
        anom = analytics.get("anomalies", {})
        lines.extend([
            "## 2. Wearable Telemetry & Trend Summary",
            f"- **Data Completeness:** {comp.get('overall_score', 'N/A')}% ({comp.get('quality_grade', 'N/A')})",
            f"- **Valid Records:** {summ.get('total_records', 0)} (Dropped: {summ.get('dropped_rows', 0)})",
            f"- **Average / Max Risk Probability:** {summ.get('average_risk', 'N/A')} / {summ.get('max_risk', 'N/A')}",
            f"- **Trend Directions:** {json.dumps(analytics.get('trend_directions', {}))}",
            f"- **Statistical Anomalies (Z-score & IQR):** {anom.get('total_anomalies', 0)} across {anom.get('anomalous_record_count', 0)} record(s)",
            "",
        ])

    shap_exp = payload.get("shap_explanation")
    if isinstance(shap_exp, dict):
        lines.extend([
            "## 3. Model Explainability (SHAP)",
            f"- **Mode / Method:** {shap_exp.get('mode', 'N/A')} — {shap_exp.get('shap_method', 'N/A')}",
            f"- **Baseline → Predicted:** `{shap_exp.get('base_value', 'N/A')}` → `{shap_exp.get('predicted_probability', 'N/A')}`",
            "",
            "| Feature | Value | SHAP Impact | Direction | Share (%) |",
            "|---|---:|---:|---|---:|",
        ])
        for c in shap_exp.get("contributions", []):
            lines.append(
                f"| {c.get('display_name', c.get('feature'))} | {c.get('value')} | "
                f"{c.get('shap_value'):+.4f} | {c.get('direction')} | {c.get('contribution_pct')}% |"
            )
        wf_ascii = shap_exp.get("waterfall", {}).get("ascii")
        if wf_ascii:
            lines.extend(["", "```text", wf_ascii, "```", ""])

    lines.append("## 4. Model Limitations & Disclaimer")
    for lim in payload.get("limitations", CLINICAL_LIMITATIONS):
        lines.append(f"- {lim}")
    return "\\n".join(lines) + "\\n"


def render_html(md_text, payload, generated_at):
    title = html.escape(str(payload.get("title", "Cardynex AI Report")))
    svg = ""
    shap_exp = payload.get("shap_explanation")
    if isinstance(shap_exp, dict):
        svg = shap_exp.get("waterfall", {}).get("svg", "")
    escaped_md = html.escape(md_text)
    return (
        "<!DOCTYPE html>\\n<html lang='en'><head><meta charset='utf-8'/>"
        f"<title>{title}</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#0f172a;}"
        "pre{background:#f8fafc;border:1px solid #cbd5e1;padding:14px;border-radius:8px;overflow-x:auto;white-space:pre-wrap;}"
        "</style></head><body>"
        f"<h1>{title}</h1><p><small>Generated: {html.escape(generated_at)}</small></p>"
        f"{svg}<pre>{escaped_md}</pre></body></html>\\n"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Standalone text-only Report Generator.")
    parser.add_argument("--input-json", help="Inline JSON report payload.")
    parser.add_argument("--input-file", help="Path to JSON report payload file.")
    parser.add_argument("--format", choices=["markdown", "html", "json"], default="markdown")
    parser.add_argument("--output-path", help="Optional output file path.")
    args = parser.parse_args(argv)
    try:
        payload = _load_json_input(args)
        if not isinstance(payload, dict):
            raise ValueError("Report payload must be a JSON object.")
        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        md_text = render_markdown(payload, generated_at)
        if args.format == "markdown":
            content = md_text
        elif args.format == "html":
            content = render_html(md_text, payload, generated_at)
        else:
            content = json.dumps({
                "generated_at": generated_at,
                "payload": payload,
                "limitations": payload.get("limitations", CLINICAL_LIMITATIONS),
            }, indent=2)

        if args.output_path:
            with open(args.output_path, "w", encoding="utf-8") as fh:
                fh.write(content)

        print(json.dumps({
            "ok": True,
            "action": "generate-report",
            "format": args.format,
            "generated_at": generated_at,
            "size_chars": len(content),
            "output_path": args.output_path,
            "content": content,
        }, indent=2))
        return 0
    except ValueError as exc:
        print(json.dumps({"ok": False, "error_type": "ValidationError", "message": str(exc)}, indent=2))
        return 2
    except Exception as exc:
        print(json.dumps({"ok": False, "error_type": type(exc).__name__, "message": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''
    out = SCRIPTS_DIR / "generate_report.py"
    out.write_text(code, encoding="utf-8")
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_text_skill() -> Dict[str, Any]:
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    w_folds = extract_wearable_lr_params()
    c_folds = extract_clinical_ensemble_params()
    bgs = extract_background_samples()

    w_json = json.dumps(w_folds, separators=(",", ":"))
    c_json = json.dumps(c_folds, separators=(",", ":"))
    w_bg_json = json.dumps(bgs["wearable"], separators=(",", ":"))
    c_bg_json = json.dumps(bgs["clinical"], separators=(",", ":"))

    generated_scripts = [
        _write_wearable_predict(w_json),
        _write_clinical_predict(c_json),
        _write_wearable_analytics(w_json),
        _write_shap_explain(w_json, c_json, w_bg_json, c_bg_json),
        _write_generate_report(),
    ]

    bundle_files: List[Path] = [SKILL_DIR / "SKILL.md"]
    bundle_files.extend(generated_scripts)
    bundle_files.extend(sorted(SAMPLES_DIR.glob("*.json")))

    # Verify strictly text-only (UTF-8 decodable, zero binary extensions)
    per_file_chars: Dict[str, int] = {}
    total_chars = 0
    for f in bundle_files:
        if f.suffix.lower() in (".pkl", ".zip", ".png", ".pdf", ".db", ".pyc"):
            raise RuntimeError(f"Binary file not allowed in text-only skill: {f}")
        text = f.read_text(encoding="utf-8")
        rel = f.relative_to(SKILL_DIR).as_posix()
        per_file_chars[rel] = len(text)
        total_chars += len(text)

    if total_chars > 6_000_000:
        raise RuntimeError(f"Exceeded Agensi 6,000,000 char limit: {total_chars:,d}")

    with zipfile.ZipFile(
        ZIP_PATH,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as zf:
        for f in bundle_files:
            zf.write(f, arcname=f.relative_to(SKILL_DIR).as_posix())

    zip_bytes = ZIP_PATH.stat().st_size
    manifest = {
        "skill_name": "cardynex-cardiovascular-ai-text",
        "version": "0.1.0",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "text_only": True,
        "third_party_dependencies_required": False,
        "decision_rf_excluded": True,
        "automated_recommendations_excluded": True,
        "total_characters": total_chars,
        "char_limit_pct": round((total_chars / 6_000_000) * 100.0, 2),
        "archive_path": str(ZIP_PATH.relative_to(REPO_ROOT).as_posix()),
        "archive_size_bytes": zip_bytes,
        "archive_size_kb": round(zip_bytes / 1024.0, 2),
        "archive_size_mb": round(zip_bytes / 1024.0 / 1024.0, 3),
        "file_count": len(bundle_files),
        "sha256": _sha256(ZIP_PATH),
        "per_file_chars": per_file_chars,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = build_text_skill()
    print(json.dumps(info, indent=2))
