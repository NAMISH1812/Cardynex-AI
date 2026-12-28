#!/usr/bin/env python3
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

    missing_counts = {k: 0 for k in WEARABLE_ORDER}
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
        resolved = {}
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

    col_scores = {k: round(((total_rows - missing_counts[k]) / total_rows) * 100.0, 2) for k in WEARABLE_ORDER}
    total_cells = total_rows * len(WEARABLE_ORDER)
    valid_cells = total_cells - sum(missing_counts.values())
    overall_score = round((valid_cells / total_cells) * 100.0, 2)

    completeness = {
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
    }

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
    metric_cols = {
        "heart_rate": "thalach",
        "blood_pressure": "trestbps",
        "cholesterol": "chol",
        "risk_probability": "risk_probability",
    }

    # Rolling averages
    rolling_averages = []
    for win in rolling_windows:
        if win <= 0:
            raise ValueError(f"Rolling window must be positive, got {win}")
        for mname, col in metric_cols.items():
            series = [float(r[col]) for r in valid_records]
            rolled = [
                round(sum(series[max(0, i - win + 1):i + 1]) / len(series[max(0, i - win + 1):i + 1]), 4)
                for i in range(len(series))
            ]
            rolling_averages.append({
                "metric": mname,
                "window": int(win),
                "timestamps": ts_strs,
                "values": rolled,
                "latest_value": rolled[-1],
                "min_value": min(rolled),
                "max_value": max(rolled),
            })

    # Daily & ISO weekly trends
    def _group_buckets(key_fn):
        buckets = {}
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
            out.append({
                "period": period,
                "record_count": len(grp),
                "avg_heart_rate": round(sum(hrs) / len(hrs), 2),
                "max_heart_rate": round(max(hrs), 2),
                "min_heart_rate": round(min(hrs), 2),
                "avg_blood_pressure": round(sum(bps) / len(bps), 2),
                "avg_cholesterol": round(sum(chols) / len(chols), 2),
                "avg_risk_probability": round(sum(risks) / len(risks), 4),
                "max_risk_probability": round(max(risks), 4),
            })
        return out

    daily_trends = _group_buckets(lambda dt: dt.strftime("%Y-%m-%d"))
    weekly_trends = _group_buckets(lambda dt: f"{dt.isocalendar().year}-W{dt.isocalendar().week:02d}")

    trend_directions = {}
    for mname, col in metric_cols.items():
        vals = [float(r[col]) for r in valid_records]
        slope = _linear_slope(vals)
        std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        thr = max(std * 0.05, 1e-4)
        trend_directions[mname] = "increasing" if slope > thr else ("decreasing" if slope < -thr else "stable")

    # Statistical anomaly detection (Z-score + IQR)
    anomalies = []
    anom_indices = set()
    by_metric = {}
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
                anomalies.append({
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
                })
                anom_indices.add(idx)
                by_metric[mname] = by_metric.get(mname, 0) + 1

    risks_all = [r["risk_probability"] for r in valid_records]
    clean_records = []
    for i, r in enumerate(valid_records):
        copy_r = {k: v for k, v in r.items() if k != "_ts"}
        copy_r["timestamp"] = ts_strs[i]
        clean_records.append(copy_r)

    return {
        "completeness": completeness,
        "summary": {
            "total_records": valid_rows,
            "dropped_rows": total_rows - valid_rows,
            "average_risk": round(sum(risks_all) / len(risks_all), 4),
            "max_risk": round(max(risks_all), 4),
            "min_risk": round(min(risks_all), 4),
        },
        "rolling_averages": rolling_averages,
        "daily_trends": daily_trends,
        "weekly_trends": weekly_trends,
        "trend_directions": trend_directions,
        "timestamp_source": ts_source,
        "anomalies": {
            "total_anomalies": len(anomalies),
            "anomalous_record_count": len(anom_indices),
            "anomaly_rate_pct": round((len(anom_indices) / valid_rows) * 100.0, 2),
            "anomalies_by_metric": by_metric,
            "anomalies": anomalies,
        },
        "records": clean_records,
    }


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
            out = {
                "timestamp_source": report["timestamp_source"],
                "trend_directions": report["trend_directions"],
                "rolling_averages": report["rolling_averages"],
                "daily_trends": report["daily_trends"],
                "weekly_trends": report["weekly_trends"],
            }
            print(json.dumps({"ok": True, "action": "trends", "result": out}, indent=2))
        else:
            print(json.dumps({"ok": True, "action": "wearable-analytics", "result": report}, indent=2))
        return 0
    except ValueError as exc:
        print(json.dumps({"ok": False, "error_type": "ValidationError", "message": str(exc)}, indent=2))
        return 2
    except Exception as exc:
        print(json.dumps({"ok": False, "error_type": type(exc).__name__, "message": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
