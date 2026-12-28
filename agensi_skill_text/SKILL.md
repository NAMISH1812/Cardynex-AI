---
name: cardynex-cardiovascular-ai-text
description: Pure text-only, stdlib-only Agensi skill for Platt-calibrated cardiovascular risk prediction (Wearable Logistic Regression & Clinical Soft-Voting Ensemble), wearable telemetry analytics, dual-model SHAP explainability, and text/HTML/JSON report generation.
version: 0.1.0
runtime: python>=3.9 (stdlib only)
delivery_mode: text_only
privacy_mode: stateless_offline
---

# Cardynex AI — Text-Only Agensi Skill

A **100% text-only, zero-dependency (Python standard library only)** cardiovascular analytics skill. Each script is completely self-contained and executes independently without sibling file imports, binary `.pkl` artifacts, Base64 blobs, external APIs, or third-party pip packages.

## Included Models & Scope

- **Wearable Logistic Regression (Platt-calibrated, 5 folds)**: Preserves all 5 folds (`SimpleImputer`, 4 engineered cardiovascular features, Yeo-Johnson `PowerTransformer`, balanced `LogisticRegression`, Platt sigmoid calibration).
- **Clinical Soft-Voting Ensemble (Platt-calibrated, 5 folds × 5 estimators)**: Preserves all 5 folds and all internal estimators (`5 LR + 5 LDA + 1,000 RF trees + 1,000 ExtraTrees + 500 GradientBoosting trees = 2,500 trees`, `ColumnTransformer` + OHE, `logit` Platt sigmoid calibration).
- **Excluded by Design**: The standalone `decision_random_forest.pkl` and all automated medical action recommendations (including threshold-based recommendation rules) are strictly excluded. Outputs report calibrated cardiovascular risk probabilities, binary classification (`0.50` cutoff), SHAP attributions, and statistical telemetry analytics only.

## Independent Scripts

Each script accepts JSON via `--input-file`, `--input-json`, or `stdin` and writes structured JSON to `stdout`:

| Script | Purpose | Dependencies |
|---|---|---|
| `scripts/wearable_predict.py` | 7-vital Platt-calibrated Wearable Logistic Regression risk prediction | Python stdlib only |
| `scripts/clinical_predict.py` | 13-feature Platt-calibrated Clinical Soft-Voting Ensemble risk prediction | Python stdlib only |
| `scripts/wearable_analytics.py` | Data completeness, rolling averages, daily/weekly trends, Z-score + IQR anomalies, and wearable risk scoring | Python stdlib only |
| `scripts/shap_explain.py` | Dual-model SHAP explainability (`--mode wearable` Exact Shapley; `--mode clinical` Antithetic Permutation Shapley) + ASCII/SVG waterfall | Python stdlib only |
| `scripts/generate_report.py` | Markdown / HTML (with inline SVG) / JSON analytical report generator with transparent clinical limitations | Python stdlib only |

## Execution Examples

```bash
# 1. Wearable risk prediction (7 vitals)
python scripts/wearable_predict.py --input-file samples/sample_wearable_patient.json

# 2. Clinical research prediction (13 clinical features)
python scripts/clinical_predict.py --input-file samples/sample_clinical_patient.json

# 3. Wearable analytics (completeness, rolling averages, daily/weekly trends, anomalies)
python scripts/wearable_analytics.py --input-file samples/sample_wearable_batch.json
python scripts/wearable_analytics.py --input-file samples/sample_wearable_batch.json --trends-only

# 4. SHAP explanations (Wearable Exact Shapley & Clinical Permutation Shapley)
python scripts/shap_explain.py --mode wearable --input-file samples/sample_wearable_patient.json --include-svg
python scripts/shap_explain.py --mode clinical --input-file samples/sample_clinical_patient.json --include-svg

# 5. Text-only report generation (Markdown / HTML / JSON)
python scripts/generate_report.py --input-file samples/sample_report_input.json --format markdown
python scripts/generate_report.py --input-file samples/sample_report_input.json --format html
```

## Example Agent Prompts

- *"Predict cardiovascular risk for this 7-vital wearable reading using `wearable_predict.py` and explain the top SHAP feature drivers using `shap_explain.py --mode wearable`."*
- *"Run the full 13-feature Clinical Soft-Voting Ensemble (`clinical_predict.py`) and compute clinical SHAP attributions (`shap_explain.py --mode clinical`)."*
- *"Analyze this multi-week wearable JSON batch with `wearable_analytics.py` for data completeness, 3-day/7-day rolling averages, weekly trends, and statistical anomalies."*
- *"Compile the prediction, wearable analytics, and SHAP explanation into a structured Markdown report using `generate_report.py`."*

## Limitations & Clinical Disclaimer

1. **No Automated Medical Recommendations**: This skill does not output medical action recommendations, prescriptions, or triage directives.
2. **Research & Decision-Support Only**: Not a certified medical device and not a substitute for diagnosis by a licensed cardiologist.
3. **Training Cohort Scope**: Trained on 862 deduplicated patients from 4 UCI Heart Disease hospital cohorts (`54.76%` positive rate); probability calibration may shift in lower-prevalence general populations.
4. **Strict Missing-Feature Validation**: Missing, `null`, `NaN`, or out-of-range required features return a structured `ValidationError` (exit code `2`) rather than silently imputing live patient inputs.
5. **Text-Only Reporting**: `generate_report.py` generates Markdown, HTML (with inline SVG), and JSON rather than binary PDF files to remain 100% compliant with text-only delivery.
