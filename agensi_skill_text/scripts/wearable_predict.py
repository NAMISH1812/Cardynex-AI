#!/usr/bin/env python3
"""Standalone text-only Wearable Logistic Regression (Platt-calibrated) predictor.

Zero external dependencies (Python standard library only). No sibling imports.
Excludes Decision Random Forest and automated medical action recommendations.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

WEARABLE_LR_FOLDS = [{"imp":[54.0,1.0,130.0,239.0,140.0,0.0,0.5],"lam":[1.30077366,5.62055322,-0.77670849,0.0261517,1.37733528,-1.99295831,-0.00178413,2.93440621,0.60614027,-0.52328053,0.75540349],"mu":[138.96297113,6.55221701,1.25839216,5.89557173,649.09138413,0.14592051,0.4741225,1.67549185,8.16867458,0.21435373,19.36173292],"sd":[31.64144557,3.6409851,0.00301715,0.23764557,166.24779447,0.1831152,0.55082061,0.45467976,1.26773582,0.40283671,26.56567338],"w":[0.28108409,0.60363498,0.14221856,0.12919073,-0.49035794,0.8263908,1.03958426,0.2157644,-0.25937755,-0.21215455,-0.43875808],"b":0.09659215,"a":-1.08335082,"pb":-0.2724756},{"imp":[54.0,1.0,130.0,240.0,140.0,0.0,0.5],"lam":[1.26846861,5.92153364,-0.75567541,0.05666512,1.43396819,-2.45114467,0.24038066,3.13266711,0.60327046,-0.53379543,0.82053391],"mu":[125.2779068,7.78319901,1.29010157,6.42979762,835.30276609,0.12160993,0.54255371,1.84029579,8.14928768,0.21177301,24.33919087],"sd":[26.82294651,4.21607514,0.00323652,0.28915722,215.06489748,0.16047413,0.65462961,0.50579689,1.21891768,0.39978399,33.80444806],"w":[0.40882882,0.64505997,0.03536424,0.27876868,-0.29842549,0.81860235,1.17961665,-0.10499948,-0.2910185,-0.17684285,-0.61398469],"b":0.11768581,"a":-0.77320816,"pb":-0.03040488},{"imp":[54.0,1.0,130.0,240.0,140.0,0.0,0.5],"lam":[1.31304495,6.37327692,-0.7106806,-0.04103708,1.43073265,-1.95853591,0.21007387,2.55101671,0.55733169,-0.51505108,0.80965989],"mu":[144.66085077,10.09834766,1.36311964,4.91388982,810.83673848,0.14797043,0.5329207,1.43573018,7.42117789,0.22205671,23.55015804],"sd":[32.16192237,5.27165978,0.00422026,0.17065427,214.46163624,0.18498024,0.63592332,0.36683191,1.13305689,0.40910596,32.32761246],"w":[0.47262313,0.56507282,-0.01826664,0.242842,-0.6675071,0.85806382,1.0563863,0.02716854,0.07810254,-0.09181181,-0.66488496],"b":0.12053352,"a":-0.80168479,"pb":-0.37591379},{"imp":[54.0,1.0,130.0,243.0,140.0,0.0,0.5],"lam":[1.22663012,6.30635942,-0.73147898,-0.21061869,1.41007041,-1.95853589,0.21595589,2.79550334,0.61292118,-0.5237923,0.81218312],"mu":[108.16426853,9.71480826,1.32846472,3.255775,754.64261252,0.14797043,0.53124684,1.60114724,8.30507045,0.21748529,23.58424028],"sd":[23.20100041,5.09877492,0.00378507,0.06455609,194.04748743,0.18498024,0.65620422,0.42043288,1.30302281,0.40623869,33.85739901],"w":[0.37214043,0.7004809,0.02765958,0.31677334,-0.32921877,0.86594083,1.10220337,0.04713121,-0.28778329,-0.12489373,-0.60838939],"b":0.12961047,"a":-0.84975889,"pb":-0.19320618},{"imp":[54.0,1.0,130.0,240.0,140.0,0.0,0.5],"lam":[1.33075104,5.99787133,-0.72718378,-0.00250268,1.44037419,-2.25030813,0.11593133,2.93414851,0.57271044,-2.2681007,0.79814255],"mu":[153.88440401,8.13199538,1.33561022,5.44785041,857.56587919,0.13161877,0.49717364,1.69727867,7.70886347,0.10842825,22.23418903],"sd":[35.84357994,4.3770961,0.0039289,0.20550533,227.69284287,0.16991911,0.60869916,0.45999477,1.17371515,0.18018954,31.96502279],"w":[0.32901612,0.68647094,0.18183677,0.26541984,-0.39937916,0.57475223,1.01043284,0.14859013,-0.348165,0.1272256,-0.58136299],"b":0.10641676,"a":-0.81083084,"pb":-0.12126985}]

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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Platt-calibrated Wearable Logistic Regression predictor.")
    parser.add_argument("--input-json", help="Inline JSON object with 7 wearable vitals.")
    parser.add_argument("--input-file", help="Path to JSON input file.")
    args = parser.parse_args(argv)
    try:
        payload = _load_json_input(args)
        row_7, resolved = validate_wearable_record(payload)
        prob, fold_probs = predict_wearable_proba(row_7)
        print(json.dumps({
            "ok": True,
            "model": "Wearable Logistic Regression (Platt-calibrated, 5 folds)",
            "risk_probability": round(prob, 6),
            "predicted_class": int(prob >= 0.5),
            "fold_probabilities": [round(p, 6) for p in fold_probs],
            "inputs": resolved,
            "note": "Risk probability estimate for research/decision-support only; no automated medical action recommendation is generated.",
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
