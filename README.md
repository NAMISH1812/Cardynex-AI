# Cardynex Core (`agensi-integration`)

**Cardynex Core** (`cardynex_core`) is a modular, frontend-independent Python architecture extracted from **Cardynex AI** for cardiovascular risk prediction, wearable telemetry analytics, SHAP explainability, clinical validation, and downloadable PDF reporting—designed for direct backend use and packaging as an AI agent skill in **Agensi**.

All UI dependencies (Streamlit, Plotly) have been decoupled from the core package. Every capability is exposed via typed, JSON-serializable dataclasses (`.to_dict()`) and a unified `CardynexService` facade with privacy-by-design defaults.

---

## Table of Contents

1. [Intended Use & Scope](#1-intended-use--scope)
2. [Dataset & Preprocessing](#2-dataset--preprocessing)
3. [Features Used to Train the Models](#3-features-used-to-train-the-models)
4. [Algorithms, Pipelines & Calibration](#4-algorithms-pipelines--calibration)
5. [Model Performance & Validation Benchmarks](#5-model-performance--validation-benchmarks)
6. [Complete Feature & Function Reference](#6-complete-feature--function-reference)
7. [Data Privacy & Safety Guards](#7-data-privacy--safety-guards)
8. [Project Architecture](#8-project-architecture)
9. [Installation & Quick Start](#9-installation--quick-start)
10. [Automated Testing](#10-automated-testing)
11. [Model Limitations & Clinical Disclaimer](#11-model-limitations--clinical-disclaimer)

---

## 1. Intended Use & Scope

### Intended Use
- **Preventive Cardiovascular Risk Triage**: Estimate binary cardiovascular disease risk probability (`0.0–1.0`) and map risk + vitals to 4 structured clinical action tiers (`Continue Monitoring`, `Rest Recommended`, `Seek Medical Attention`, `Emergency Alert`).
- **Dual-Mode Assessment**:
  - **Wearable Mode**: Everyday smartwatch/wearable checkups and batch telemetry analysis using 7 accessible patient/wearable metrics.
  - **Full Clinical Mode**: Higher-accuracy clinical decision support when all 13 hospital workup attributes (including ECG, chest pain type, fluoroscopy, and thalassemia results) are available.
- **Explainable Analytics & Reporting**: Provide per-patient SHAP feature attributions, waterfall plots, wearable trend/anomaly analytics, and downloadable ReportLab PDF reports for patients, clinicians, and AI agents (Agensi).

### Out-of-Scope / Non-Intended Use
- **Not a Certified Medical Device**: Cardynex Core is a decision-support and analytics software package, **not** an FDA/CE-cleared diagnostic tool.
- **Not a Substitute for Clinical Diagnosis**: Outputs must be reviewed by a licensed healthcare professional and must never be used as the sole basis for initiating, modifying, or discontinuing medical treatment.
- **Not for Autonomous Emergency Triage**: Acute cardiac symptoms require immediate emergency medical services regardless of model predictions.

---

## 2. Dataset & Preprocessing

Models are trained and evaluated on a unified multi-hospital dataset built by merging all **4 official UCI Machine Learning Repository Heart Disease cohorts** (`dataset/processed.combined.data`):

| Source Cohort File | Institution | Raw Rows | Raw Positive Rate |
|---|---|---:|---:|
| `dataset/processed.cleveland.data` | Cleveland Clinic Foundation (USA) | 303 | 45.87% |
| `dataset/processed.hungarian.data` | Hungarian Institute of Cardiology (Budapest) | 294 | 36.05% |
| `dataset/processed.switzerland.data` | University Hospital Zurich & Basel (Switzerland) | 123 | 93.50% |
| `dataset/processed.va.data` | V.A. Medical Center, Long Beach, CA (USA) | 200 | 74.50% |
| **Total Raw Combined** | **4 Hospitals** | **920** | **55.34%** |
| **Unified Cleaned (`dataset/processed.combined.data`)** | **Deduplicated & Quality-Filtered** | **862** | **54.76%** (`472` pos / `390` neg) |

### Data Cleaning & Split Protocol
1. **Missing Value Normalization**: `?` markers and physiologically impossible `0` values in resting blood pressure (`trestbps <= 0`) and serum cholesterol (`chol <= 0`) are converted to `NaN`.
2. **Target Binarization**: Original angiographic severity (`num` in `{0, 1, 2, 3, 4}`) is binarized to `0` (no disease) vs. `1` (cardiovascular disease present).
3. **Sparse Row Filtering & Deduplication**: Rows missing ≥4 of the 7 core wearable vitals are dropped, and exact duplicates across the 7 core vitals are removed to guarantee zero train/test overlap (`920 → 862` unique patients).
4. **Stratified Train / Holdout Split**: `80%` development/training set (**`689` rows**) and `20%` final holdout set (**`173` rows**, `95` positive / `78` negative, `54.91%` positive rate), stratified on `num` (`random_state=42`).
5. **Leakage-Free In-Fold Imputation & Scaling**: All imputers (`SimpleImputer`), scalers (`PowerTransformer`), encoders (`OneHotEncoder`), and calibrators (`CalibratedClassifierCV`) are fitted strictly inside training folds—never on the full dataset or holdout split.

---

## 3. Features Used to Train the Models

### A. Wearable Mode — 7 Core Vitals (`HAZARD_FEATURE_COLUMNS`)

| Feature | Clinical Meaning | Units / Domain | Accepted JSON/CSV Aliases |
|---|---|---|---|
| `age` | Patient age | Years (`> 0`, `≤ 130`) | `age` |
| `sex` | Biological sex | `0` = Female, `1` = Male | `sex` |
| `trestbps` | Resting blood pressure | mmHg (`> 0`) | `blood_pressure`, `bp`, `resting_bp` |
| `chol` | Serum cholesterol | mg/dL (`> 0`) | `cholesterol` |
| `thalach` | Maximum / current heart rate | bpm (`> 0`) | `heart_rate`, `hr`, `max_heart_rate` |
| `exang` | Exercise-induced angina | `0` = No, `1` = Yes | `exercise_angina` |
| `oldpeak` | ST depression induced by exercise | mm (`≥ 0.0`) | `st_depression` |

### B. Full Clinical Mode — 6 Additional Diagnostic Features (`CLINICAL_FEATURE_COLUMNS` = 13 total)

| Feature | Clinical Meaning | Domain | Encoding |
|---|---|---|---|
| `cp` | Chest pain type (1: typical angina, 2: atypical, 3: non-anginal, 4: asymptomatic) | `{1, 2, 3, 4}` | One-Hot Encoded |
| `fbs` | Fasting blood sugar `> 120 mg/dL` | `{0, 1}` | Numeric |
| `restecg` | Resting electrocardiographic results | `{0, 1, 2}` | One-Hot Encoded |
| `slope` | Slope of peak exercise ST segment | `{1, 2, 3}` | One-Hot Encoded |
| `ca` | Number of major vessels colored by fluoroscopy | `{0, 1, 2, 3}` | Numeric |
| `thal` | Thalassemia test result (3: normal, 6: fixed defect, 7: reversible defect) | `{3, 6, 7}` | One-Hot Encoded |

### C. 4 Domain-Engineered Cardiovascular Features (Row-Level, Zero Leakage)

Computed identically in both modes via `engineer_cardiovascular_features()` / `engineer_wearable_array()`:
- `hr_reserve_ratio = thalach / max(220 - age, 1)` — Ratio of achieved heart rate to age-predicted maximum heart rate.
- `rate_pressure_product = (thalach * trestbps) / 1000.0` — Myocardial oxygen demand index.
- `oldpeak_x_exang = oldpeak * exang` — Ischemic exercise stress interaction.
- `age_x_oldpeak = age * oldpeak` — Age-weighted ST depression interaction.

### D. Decision Intelligence Model Features (4 Features)
Uses `['heart_rate', 'blood_pressure', 'cholesterol', 'risk_probability']` to classify into 4 action recommendations:
- `0` (`risk < 0.30`): **Continue Monitoring**
- `1` (`0.30 ≤ risk < 0.60`): **Rest Recommended**
- `2` (`0.60 ≤ risk < 0.80`): **Seek Medical Attention**
- `3` (`risk ≥ 0.80`): **Emergency Alert**

---

## 4. Algorithms, Pipelines & Calibration

| Production Role | Model Artifact | Algorithm & Preprocessing Pipeline | Calibration |
|---|---|---|---|
| **Wearable Hazard Model** (7 vitals + 4 engineered) | `models/wearable_logistic_regression.pkl` | `SimpleImputer(median) → engineer_wearable_array → PowerTransformer(yeo-johnson) → LogisticRegression(class_weight="balanced", max_iter=1000)` | **Platt Scaling** (`CalibratedClassifierCV(method="sigmoid", cv=5)`) |
| **Full Clinical Hazard Model** (13 clinical + 4 engineered + OHE) | `models/clinical_soft_voting_ensemble.pkl` | `engineer_cardiovascular_features → ColumnTransformer(num: Imputer+PowerTransformer, cat: Imputer+OneHotEncoder) → VotingClassifier(voting="soft")[Balanced LR, LDA, Tuned RF (d=5, leaf=4), Tuned ExtraTrees (d=6, leaf=3), GradientBoosting (lr=0.04, d=2)]` | **Platt Scaling** (`CalibratedClassifierCV(method="sigmoid", cv=5)`) |
| **Decision Intelligence Model** | `models/decision_random_forest.pkl` | `RandomForestClassifier(n_estimators=100, random_state=42)` trained strictly on development-split calibrated probabilities + vitals | N/A (4-class action classifier) |

---

## 5. Model Performance & Validation Benchmarks

### A. Final 173-Row Holdout Set Evaluation (`n = 173`: 95 positive, 78 negative)

Models were trained strictly on the 689-row development split and evaluated once on the untouched 173-row holdout split:

| Model | Accuracy | Sensitivity (TPR) | Specificity (TNR) | Precision | F1 | ROC-AUC | Brier Score | ECE (10 bins) | Confusion Matrix (`TN, FP / FN, TP`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Wearable LR (Uncalibrated)* | *0.7572* | *0.7789* | *0.7308* | *0.7789* | *0.7789* | *0.8314* | *0.1650* | *0.0631* | `57, 21 / 21, 74` |
| **Wearable LR (Platt Scaling — Saved)** | **`0.7630`** | **`0.8105`** | `0.7051` | `0.7700` | **`0.7897`** | `0.8312` | **`0.1647`** | **`0.0564`** | `55, 23 / 18, 77` |
| *Clinical Ensemble (Uncalibrated)* | *0.8382* | *0.8632* | *0.8077* | *0.8454* | *0.8542* | *0.9020* | *0.1242* | *0.0913* | `63, 15 / 13, 82` |
| **Clinical Ensemble (Platt Scaling — Saved)** | `0.8324` | **`0.8632`** | `0.7949` | `0.8367` | `0.8497` | **`0.9035`** | **`0.1227`** | **`0.0602`** | `62, 16 / 13, 82` |

### B. 5×5 Nested Stratified CV Calibration Comparison (`n_dev = 689`, Holdout Untouched)

| Configuration | Accuracy (5-Fold) | Sensitivity (TPR) | Specificity (TNR) | ROC-AUC (Mean / OOF) | Brier Score | ECE (10 bins) |
|---|---:|---:|---:|---:|---:|---:|
| Wearable LR (Uncalibrated) | `0.7794 ± 0.0184` | `0.7506 ± 0.0299` | `0.8142 ± 0.0407` | `0.8491` / `0.8476` | `0.1579` | `0.0319` |
| **Wearable LR (Platt Scaling)** | `0.7896 ± 0.0181` | **`0.8037 ± 0.0217`** | `0.7726 ± 0.0314` | `0.8495` / **`0.8488`** | **`0.1569`** | `0.0414` |
| Wearable LR (Isotonic) | `0.7910 ± 0.0139` | `0.7956 ± 0.0328` | `0.7854 ± 0.0430` | `0.8501` / `0.8468` | `0.1572` | `0.0487` |
| Clinical Ensemble (Uncalibrated) | `0.8114 ± 0.0202` | `0.8302 ± 0.0361` | `0.7883 ± 0.0265` | `0.8871` / `0.8845` | `0.1355` | `0.0272` |
| **Clinical Ensemble (Platt Scaling)** | `0.8113 ± 0.0181` | `0.8408 ± 0.0315` | `0.7754 ± 0.0363` | **`0.8885`** / **`0.8864`** | **`0.1330`** | `0.0262` |
| Clinical Ensemble (Isotonic) | `0.8157 ± 0.0149` | `0.8409 ± 0.0403` | `0.7850 ± 0.0438` | `0.8874` / `0.8844` | `0.1339` | `0.0256` |

### C. Automated Data Leakage Audit (**6 / 6 Checks Passed** in Both Modes)
1. `target_column_exclusion` — Confirmed `num` is excluded from features.
2. `train_test_duplicate_overlap` — Confirmed 0 identical feature rows overlap across train and test splits.
3. `scaler_isolation` — Confirmed `SimpleImputer` and `StandardScaler` fit strictly on `X_train`.
4. `single_feature_target_leakage` — Confirmed no proxy feature has `|r| ≥ 0.90` or single-feature `AUC ≥ 0.95`.
5. `train_test_class_balance` — Confirmed balanced positive prevalence across splits (`diff < 1%`).
6. `label_permutation_sanity` — Confirmed shuffled-label sanity training yields chance-level ROC-AUC.

---

## 6. Complete Feature & Function Reference

### Unified Service Facade (`CardynexService` in `cardynex_core/service.py`)

| Feature Area | `CardynexService` Method | Description | Return Schema |
|---|---|---|---|
| **Wearable Checkup** | `assess_patient(age, sex, blood_pressure, cholesterol, heart_rate, exang, oldpeak, username=None, persist=False)` | Single-patient risk & decision assessment using Platt-scaled Wearable LR. | `RiskAssessment` |
| **Clinical Checkup** | `assess_clinical_patient(age, sex, cp, blood_pressure, cholesterol, fbs, restecg, heart_rate, exang, oldpeak, slope, ca, thal, ...)` | Full 13-feature clinical risk & decision assessment using Platt-scaled Soft-Voting Ensemble. | `RiskAssessment` |
| **Live Telemetry** | `simulate_live_monitoring(count=1, seed=None)` | Generates bounded, seedable synthetic wearable readings with live risk predictions. | `List[RiskAssessment]` |
| **Wearable CSV Batch** | `analyze_wearable_csv(source, is_csv_content=False, strict=False)` | Validates, cleans, and batch-scores wearable CSV files or raw CSV strings. | `WearableBatchResult` |
| **Wearable JSON Batch** | `analyze_wearable_json(source, is_json_content=False, strict=False)` | Batch-scores wearable JSON files, raw JSON strings, Python lists, or wrapped dicts (`records`/`data`/`readings`/`items`). | `WearableBatchResult` |
| **Clinical Batch** | `analyze_clinical_batch(source, input_format="auto", is_raw_content=False, strict=True)` | Batch-scores 13-feature clinical data; strictly blocks missing clinical features by default. | `WearableBatchResult` |
| **Wearable Analytics** | `compute_wearable_analytics(source, input_format="auto", is_raw_content=False, rolling_windows=(3, 7), z_threshold=2.0, iqr_multiplier=1.5)` | Computes data completeness scores & grades, multi-window rolling averages, daily & ISO weekly trends, trend directions, and dual Z-score + IQR statistical anomaly detection. | `WearableAnalyticsReport` |
| **Health Analytics** | `get_health_report(username)` / `export_health_report(username, fmt="json")` | Aggregates longitudinal patient KPIs, risk distributions, vital trends, and exports to `json`, `csv`, or `markdown`. | `HealthReport` / `str` |
| **PDF Reports** | `generate_pdf_report(username=None, output_path=None, assessment=None, wearable_analytics=None, explanation=None, global_shap=None, validation_report=None, ...)` | Generates downloadable ReportLab PDF reports containing executive summaries, embedded headless charts, SHAP explanations, CV tables, and clinical limitations. | `PdfReportResult` |
| **Alert Management** | `get_alert_report(username)` / `export_alert_report_csv(username)` | Evaluates `High (>0.60)` / `Critical (>0.85)` alerts, builds alert timelines, safety recommendations, and CSV exports. | `AlertReport` / `str` |
| **SHAP Explanations** | `explain_patient(..., include_waterfall_image=False, waterfall_output_path=None, image_format="png")` / `render_waterfall_plot(...)` | Individual SHAP feature contributions, risk vs. protective drivers, natural-language summary, cumulative waterfall data, and headless PNG/SVG waterfall plots. | `IndividualExplanation` / `WaterfallPlotData` |
| **Global SHAP** | `get_shap_importance_rankings(dataset_path=..., wearable_df=None)` | Computes ranked global `mean(|SHAP|)` and signed `mean(SHAP)` importance across datasets or wearable batches. | `GlobalShapReport` |
| **Model Validation** | `validate_models(n_splits=5, feature_set="clinical", include_engineered_features=True, tune_threshold=True, ...)` / `check_data_leakage(...)` | Stratified K-Fold CV (accuracy, TPR, TNR, ROC-AUC, Brier, calibration curves + ECE, headless plots) and 6 automated data leakage checks. | `ModelValidationReport` / `DataLeakageReport` |
| **Calibration Suite** | `compare_calibrations(holdout_test_size=0.2, outer_splits=5, inner_splits=5, include_plots=False)` | Runs 5×5 Nested Stratified CV comparing Uncalibrated vs. Platt Scaling vs. Isotonic Regression across both modes with holdout untouched. | `CalibrationComparisonReport` |
| **Model Training** | `train_and_evaluate(dataset_path=..., save_artifacts=False, include_xgboost=False)` | End-to-end dual-mode training, Platt calibration, holdout evaluation, and optional artifact persistence. | `TrainingPipelineResult` |
| **AI Assistant** | `ask_health_assistant(question, username=None, assessment=None)` | Patient-context wellness Q&A via OpenAI-compatible/Groq LLM endpoint with `<think>` tag stripping (disabled by default for privacy). | `AssistantResponse` |
| **Privacy & Discovery** | `get_privacy_status()` / `list_capabilities()` / `invoke_capability(name, **kwargs)` | Inspects active privacy controls, enumerates all 36 Agensi skill capabilities (with categories & parameter lists), and dynamically invokes any capability with JSON-serializable output. | `Dict` / `List[Dict]` / `Any` |

### Lower-Level Module Functions
- **`cardynex_core.data.preprocessing`**: `build_combined_uci_dataset`, `load_cleveland_dataset`, `engineer_cardiovascular_features`, `engineer_wearable_array`, `preprocess_dataset`
- **`cardynex_core.data.wearable`**: `normalize_wearable_columns`, `clean_wearable_dataframe`, `load_raw_wearable_csv`, `load_wearable_csv`, `load_raw_wearable_json`, `load_wearable_json`, `load_raw_wearable_data`, `generate_simulated_metrics`, `simulate_wearable_readings`
- **`cardynex_core.ml.models`**: `ModelRegistry`, `load_model`, `save_model`
- **`cardynex_core.ml.training`**: `train_wearable_logistic_regression`, `train_clinical_soft_voting_ensemble`, `train_soft_voting_ensemble`, `train_logistic_regression`, `train_random_forest`, `train_xgboost`, `train_decision_model`, `generate_risk_probabilities`, `generate_decision_labels`, `create_decision_dataset`, `run_training_pipeline`
- **`cardynex_core.ml.inference`**: `CardiovascularPredictor` (`predict`, `predict_clinical`, `predict_live_simulation`, `predict_wearable_batch`, `predict_clinical_batch`)
- **`cardynex_core.ml.evaluation`**: `evaluate_model`, `create_comparison_table`, `compute_feature_importance`, `compute_roc_data`
- **`cardynex_core.ml.validation`**: `cross_validate_model`, `compute_sensitivity_specificity`, `compute_calibration_data`, `render_calibration_plot`, `run_data_leakage_checks`, `run_model_validation_suite`
- **`cardynex_core.ml.calibration`**: `build_wearable_lr_pipeline`, `build_clinical_ensemble_pipeline`, `build_calibrated_estimator`, `evaluate_nested_cv_calibration`, `run_calibration_comparison`
- **`cardynex_core.ml.explainability`**: `ShapExplainer` (`explain_individual`, `compute_feature_contributions`, `compute_importance_rankings`, `render_waterfall_plot`)
- **`cardynex_core.analytics.risk`**: `classify_risk_level`, `classify_health_status`, `generate_monitoring_insight`
- **`cardynex_core.analytics.alerts`**: `evaluate_alert`, `generate_safety_recommendation`, `build_alert_report`, `export_alert_report_csv`
- **`cardynex_core.analytics.reporting`**: `build_health_report`, `export_health_report_csv`, `export_health_report_json`, `export_health_report_markdown`
- **`cardynex_core.analytics.wearable`**: `compute_data_completeness`, `compute_rolling_averages`, `compute_daily_and_weekly_trends`, `detect_statistical_anomalies`, `build_wearable_analytics_report`
- **`cardynex_core.analytics.pdf_reports`**: `generate_cardiovascular_pdf_report`, `DEFAULT_CLINICAL_LIMITATIONS`
- **`cardynex_core.storage`**: `HealthRepository`, `append_health_record_csv`, `UserAuthService` (bcrypt with stdlib PBKDF2-HMAC fallback)
- **`cardynex_core.assistant`**: `HealthAssistantEngine`, `build_patient_context`, `strip_think_tags`, `QUICK_QUESTIONS`
- **`cardynex_core.privacy`**: `PrivacyConfig`, `SensitiveDataFilter`, `redact_text`, `sanitize_payload`, `configure_privacy_logging`, `get_safe_logger`

---

## 7. Data Privacy & Safety Guards

1. **In-Memory Processing by Default**: `CardynexService()` and `HealthRepository()` default to SQLite `:memory:` (`DEFAULT_DB_PATH = ":memory:"`), `persist=False` on assessments, and in-memory bytes/base64 outputs on PDFs and plots—no patient data is written to disk unless explicitly opted in.
2. **External API Calls Disabled by Default**: `allow_external_api=False` blocks all outbound LLM HTTP requests (`requests.post`) and avoids loading external API credentials unless the caller explicitly passes `allow_external_api=True`.
3. **Automatic PII/PHI/Secret Log Redaction**: `SensitiveDataFilter` is attached automatically on import to scrub Bearer tokens, API keys (`gsk_`, `sk-`, `ghp_`, `gho_`), passwords, emails, usernames, patient IDs, and clinical vitals from log records and error messages.
4. **Strict Missing Clinical Feature Prevention**: `MissingClinicalFeaturesError` blocks single-patient, batch, and SHAP predictions whenever any required wearable (7) or clinical (13) feature is missing, `None`, `NaN`, non-finite (`±inf`), boolean, or blank—preventing silent inference-time imputation.

---

## 8. Project Architecture

```text
cardynex_core/
├── __init__.py              # Public API exports & automatic privacy logging setup
├── config.py                # Paths, feature schemas, thresholds, privacy defaults
├── schemas.py               # Typed JSON-serializable dataclasses & MissingClinicalFeaturesError
├── privacy.py               # PII/PHI/secret log redaction filter & PrivacyConfig
├── service.py               # High-level CardynexService facade (Agensi skill entry point)
├── data/
│   ├── preprocessing.py     # Multi-cohort UCI merger, cleaning, feature engineering, split/scale
│   └── wearable.py          # CSV & JSON ingestion, column alias normalization, bounded simulation
├── ml/
│   ├── models.py            # Lazy-loading ModelRegistry (wearable, clinical, decision) & joblib I/O
│   ├── training.py          # Platt-calibrated Wearable LR, Clinical Soft-Voting Ensemble, Decision RF
│   ├── inference.py         # Single-patient & batch inference with strict missing-feature guards
│   ├── evaluation.py        # Holdout classification metrics, ROC data, feature importance
│   ├── validation.py        # Stratified K-Fold CV, calibration curves, 6 data leakage checks
│   ├── calibration.py       # 5×5 Nested Stratified CV calibration benchmark (Platt vs. Isotonic)
│   └── explainability.py    # SHAP individual contributions, global rankings, headless waterfall plots
├── analytics/
│   ├── risk.py              # Risk level, health status, and monitoring insight classification
│   ├── alerts.py            # Alert thresholds, safety recommendations, timeline & CSV export
│   ├── reporting.py         # Longitudinal health report builder + JSON / CSV / Markdown exporters
│   ├── wearable.py          # Completeness scores, rolling averages, daily/weekly trends, anomaly detection
│   └── pdf_reports.py       # ReportLab downloadable PDF report generator with embedded charts
├── storage/
│   ├── repository.py        # Configurable SQLite HealthRepository (default :memory:) & CSV logger
│   └── auth.py              # Optional UserAuthService (bcrypt / PBKDF2-HMAC fallback)
└── assistant/
    └── engine.py            # Privacy-gated LLM assistant engine & <think> tag sanitizer
dataset/
├── processed.cleveland.data
├── processed.hungarian.data
├── processed.switzerland.data
├── processed.va.data
└── processed.combined.data  # Unified 862-patient preprocessed dataset
models/
├── wearable_logistic_regression.pkl    # Platt-scaled Wearable LR
├── clinical_soft_voting_ensemble.pkl   # Platt-scaled Clinical Soft-Voting Ensemble
└── decision_random_forest.pkl          # Clinical action recommendation model
tests/
├── test_cardynex_core.py    # 26 core integration & unit tests
└── test_new_features.py     # 10 targeted automated feature & edge-case tests
```

---

## 9. Installation & Quick Start

```bash
# Core installation (editable)
pip install -e .

# With PDF reports, plotting, auth, and dev extras
pip install -e ".[pdf,plots,auth,dev]"
```

```python
from cardynex_core import CardynexService

# Privacy-first defaults: in-memory SQLite (:memory:) & external APIs disabled
with CardynexService() as service:
    # 1. Wearable-mode assessment (7 vitals — Platt-scaled Logistic Regression)
    wearable_res = service.assess_patient(
        age=55, sex=1, blood_pressure=150, cholesterol=260,
        heart_rate=145, exang=1, oldpeak=2.5,
        username="patient_01", persist=True,
    )

    # 2. Full clinical-mode assessment (13 features — Platt-scaled Soft-Voting Ensemble)
    clinical_res = service.assess_clinical_patient(
        age=55, sex=1, cp=4, blood_pressure=150, cholesterol=260,
        fbs=0, restecg=2, heart_rate=145, exang=1, oldpeak=2.5,
        slope=2, ca=1, thal=7,
    )

    # 3. SHAP explainability + headless waterfall plot
    explanation = service.explain_patient(
        age=55, sex=1, blood_pressure=150, cholesterol=260,
        heart_rate=145, exang=1, oldpeak=2.5,
        include_waterfall_image=True,
    )

    # 4. Wearable JSON/CSV analytics (completeness, rolling averages, daily/weekly trends, anomalies)
    # analytics = service.compute_wearable_analytics("path/to/wearable.json")

    # 5. Downloadable ReportLab PDF report (in-memory base64 or file output)
    pdf = service.generate_pdf_report(
        username="patient_01",
        assessment=wearable_res,
        explanation=explanation,
        output_path=None,  # set a path to save to disk
    )
```

---

## 10. Automated Testing

Run the full automated test suite (**36 tests** across `tests/test_cardynex_core.py` and `tests/test_new_features.py`):

```bash
python -m unittest discover -s tests -v
```

---

## 11. Model Limitations & Clinical Disclaimer

1. **Historical Multi-Hospital Cohort Bias**: The 862-patient combined dataset originates from four 1980s–1990s cardiology referral cohorts (Cleveland, Hungarian, Switzerland, VA Long Beach) with a `54.76%` disease prevalence—higher than general outpatient populations. Probability calibration may shift in lower-prevalence screening populations.
2. **Non-Uniform Feature Missingness Across Hospitals**: Diagnostic variables such as `ca` (fluoroscopy) and `thal` (thalassemia) have high missingness in non-Cleveland cohorts; training pipelines rely on in-fold imputation, whereas inference strictly rejects missing required inputs (`MissingClinicalFeaturesError`) to avoid unverified imputation on live patients.
3. **Wearable vs. Clinical Accuracy Gap**: Wearable-mode predictions (`76.3%` holdout accuracy, `0.831` ROC-AUC) intentionally omit hospital diagnostic tests (`cp`, `ca`, `thal`, `slope`, `restecg`, `fbs`) and therefore have lower discriminative power than Full Clinical Mode (`83.2%` holdout accuracy, `0.904` ROC-AUC).
4. **Probabilistic Uncertainty**: Predicted probabilities carry statistical uncertainty (holdout ECE `0.0564` wearable / `0.0602` clinical) and should be interpreted alongside longitudinal trends, SHAP explanations, and clinician judgment.
5. **Not Medical Advice**: This software is provided strictly for educational, research, and clinical decision-support prototyping. Always consult a qualified medical professional for diagnosis or treatment.
