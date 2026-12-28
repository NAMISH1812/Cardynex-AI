---
name: cardynex-cardiovascular-ai
description: Frontend-independent cardiovascular risk prediction (Wearable Logistic Regression & Clinical Soft-Voting Ensemble), wearable telemetry & trend analytics, SHAP explainability, and downloadable ReportLab PDF reporting via a unified JSON CLI.
version: 0.1.0
entrypoint: scripts/cardynex_cli.py
runtime: python>=3.10
privacy_mode: in_memory_offline
---

# Cardynex AI — Agensi Skill

A modular, privacy-first cardiovascular analytics and explainable ML skill backed by `CardynexService`.

- **In-memory processing by default** (`db_path=":memory:"`, zero patient persistence to disk unless `--output-path` is explicitly provided).
- **Offline by default** (`allow_external_api=False`, zero outbound network calls).
- **Automatic PII/PHI/secret log redaction** via `SensitiveDataFilter`.
- **Strict clinical input validation** (`MissingClinicalFeaturesError` blocks predictions whenever any required wearable or clinical feature is missing, `null`, `NaN`, or non-finite).

## Capabilities

| CLI Action | Underlying Model / Engine | Description |
|---|---|---|
| `capabilities` | `CardynexService` | Returns JSON metadata of all supported CLI actions and active privacy status. |
| `wearable-predict` | Platt-scaled Wearable Logistic Regression (`7` vitals + `4` engineered) | Single-patient cardiovascular risk probability, health status, clinical recommendation, and alert trigger. |
| `clinical-predict` | Platt-scaled Clinical Soft-Voting Ensemble (`13` features + `4` engineered + OHE) | High-accuracy full clinical research prediction (holdout ROC-AUC `0.9035`, TPR `86.32%`, ECE `0.0602`). |
| `clinical-batch` | Platt-scaled Clinical Soft-Voting Ensemble | Batch 13-feature clinical risk predictions with strict missing-feature enforcement. |
| `wearable-analytics` | Wearable LR + Analytics Engine | Full wearable JSON/CSV analysis: data completeness scores, rolling averages, daily/weekly trends, Z-score + IQR anomaly detection, and batch risk scoring. |
| `trends` | Wearable Analytics Engine | Focused longitudinal trend analysis: rolling averages, daily/weekly buckets, and linear trend directions. |
| `explain` | SHAP `ExactExplainer` | Individual SHAP feature contributions, risk vs. protective drivers, natural-language summary, cumulative waterfall data, and optional PNG/SVG waterfall plot. |
| `shap-rankings` | SHAP `ExactExplainer` | Global `mean(|SHAP|)` importance rankings across the bundled combined dataset or a custom wearable batch. |
| `pdf-report` | ReportLab + Headless Matplotlib | Generates a multi-section PDF report (executive summary, embedded charts, SHAP explanations, clinical limitations) to `--output-path` and/or base64 JSON. |

## Execution Instructions

Run the unified CLI with JSON input via `--input-file`, `--input-json`, or `stdin`. All commands emit structured JSON to `stdout`:

```bash
# 1. Discover capabilities & privacy status
python scripts/cardynex_cli.py capabilities

# 2. Wearable risk prediction (7 vitals)
python scripts/cardynex_cli.py wearable-predict --input-file samples/sample_wearable_patient.json

# 3. Clinical research prediction (13 clinical features)
python scripts/cardynex_cli.py clinical-predict --input-file samples/sample_clinical_patient.json

# 4. Wearable analytics (completeness, rolling averages, daily/weekly trends, anomalies)
python scripts/cardynex_cli.py wearable-analytics --input-file samples/sample_wearable_batch.json

# 5. Focused trend analysis
python scripts/cardynex_cli.py trends --input-file samples/sample_wearable_batch.json

# 6. SHAP individual explanation (+ optional waterfall PNG)
python scripts/cardynex_cli.py explain --input-file samples/sample_wearable_patient.json
python scripts/cardynex_cli.py explain --input-file samples/sample_wearable_patient.json --waterfall-path out/waterfall.png

# 7. Global SHAP importance rankings
python scripts/cardynex_cli.py shap-rankings --input-file samples/sample_wearable_batch.json

# 8. Downloadable ReportLab PDF report
python scripts/cardynex_cli.py pdf-report --input-file samples/sample_pdf_request.json --output-path out/report.pdf

# Inline JSON via stdin
cat samples/sample_wearable_patient.json | python scripts/cardynex_cli.py wearable-predict
```

## Input Formats (JSON)

### Wearable Patient (`wearable-predict`, `explain`)
Requires all 7 numeric fields (aliases `blood_pressure`/`trestbps`, `cholesterol`/`chol`, `heart_rate`/`thalach` accepted):
```json
{
  "age": 55,
  "sex": 1,
  "blood_pressure": 150,
  "cholesterol": 260,
  "heart_rate": 145,
  "exang": 1,
  "oldpeak": 2.5
}
```

### Clinical Research Patient (`clinical-predict`)
Requires all 13 clinical fields:
```json
{
  "age": 55,
  "sex": 1,
  "cp": 4,
  "blood_pressure": 150,
  "cholesterol": 260,
  "fbs": 0,
  "restecg": 2,
  "heart_rate": 145,
  "exang": 1,
  "oldpeak": 2.5,
  "slope": 2,
  "ca": 1,
  "thal": 7
}
```

### Wearable Batch (`wearable-analytics`, `trends`, `shap-rankings`)
JSON array of objects or `{"records": [...]}` (optional ISO-8601 `timestamp`, optional `rolling_windows`, `z_threshold`, `iqr_multiplier`).

## Example Agent Prompts

- *"Run a wearable cardiovascular risk checkup for a 55-year-old male with BP 150, cholesterol 260, heart rate 145, exercise angina yes, and oldpeak 2.5, and explain the top SHAP drivers."*
- *"Evaluate this 13-feature clinical workup using the Clinical Soft-Voting Ensemble and report risk probability and recommended action."*
- *"Analyze this 10-day smartwatch JSON export for data completeness, 3-day/7-day rolling averages, weekly trends, and statistical anomalies."*
- *"Generate a downloadable clinical PDF report summarizing the patient's risk assessment, wearable trends, SHAP explanation, and model limitations."*

## Limitations & Clinical Disclaimer

1. **Decision Support Only**: Not a certified medical device and not a substitute for diagnosis by a licensed cardiologist.
2. **Cohort Scope**: Trained on 862 deduplicated patients from 4 UCI Heart Disease hospital cohorts (`54.76%` positive prevalence); performance may vary in lower-prevalence general screening populations.
3. **Wearable vs. Clinical Accuracy**: Wearable mode (`76.30%` holdout accuracy, `0.8312` ROC-AUC) omits hospital imaging/ECG tests included in Clinical mode (`83.24%` holdout accuracy, `0.9035` ROC-AUC).
4. **No Silent Imputation at Inference**: Missing required features raise a structured validation error rather than guessing clinical values.
5. **Text-Only Delivery Note**: `pdf-report` and waterfall images are binary artifacts; by default the CLI omits base64 payloads from `stdout` unless `--include-base64` / `--include-waterfall-base64` is explicitly passed.
