# Cardynex Core (`agensi-integration`)

Modular, frontend-independent Python architecture extracted from **Cardynex AI** for packaging as an AI agent skill in **Agensi**.

All Streamlit, Plotly, and Matplotlib dependencies have been removed from the core package (`cardynex_core`). Every capability is exposed via typed, JSON-serializable dataclasses and a unified `CardynexService` facade.

## Package Architecture

```text
cardynex_core/
├── config.py                # Paths, feature schemas, risk/alert thresholds, decision mappings
├── schemas.py               # Typed, JSON-serializable dataclasses (.to_dict())
├── service.py               # High-level CardynexService facade (Agensi skill entry point)
├── data/
│   ├── preprocessing.py     # UCI Cleveland dataset loading, cleaning, binary target encoding, scaling
│   └── wearable.py          # Wearable CSV validation/cleaning & bounded telemetry simulation
├── ml/
│   ├── models.py            # Lazy-loading ModelRegistry & joblib persistence
│   ├── training.py          # LogisticRegression, RandomForest, optional XGBoost, Decision RF pipeline
│   ├── evaluation.py        # Accuracy, recall, F1, confusion matrix, ROC-AUC data, feature importance
│   ├── explainability.py    # SHAP individual explanations, feature contributions, importance rankings & waterfall plots
│   ├── validation.py        # Stratified K-Fold CV, sensitivity, specificity, ROC-AUC, Brier, calibration & leakage checks
│   └── inference.py         # Single-patient, simulated live, and batch wearable inference
├── analytics/
│   ├── risk.py              # Risk level, health status, and monitoring insight classification
│   ├── alerts.py            # Alert thresholds, safety recommendations, alert timeline & CSV export
│   ├── reporting.py         # Health analytics report builder + JSON / CSV / Markdown exporters
│   ├── pdf_reports.py       # Downloadable ReportLab PDF reports (summaries, charts, SHAP explanations & limitations)
│   └── wearable.py          # Wearable analytics: completeness scores, rolling averages, daily/weekly trends & anomaly detection
├── storage/
│   ├── repository.py        # Configurable SQLite HealthRepository (no import-time side effects) & CSV logger
│   └── auth.py              # Optional bcrypt-backed UserAuthService
└── assistant/
    └── engine.py            # LLM health assistant client (Groq/OpenAI-compatible) & <think> sanitizer
```

## Quick Start

```python
from cardynex_core import CardynexService

with CardynexService(db_path=":memory:") as service:
    # 1. Single-patient cardiovascular risk & decision assessment
    assessment = service.assess_patient(
        age=55,
        sex=1,
        blood_pressure=150,
        cholesterol=260,
        heart_rate=145,
        exang=1,
        oldpeak=2.5,
        username="patient_01",
        persist=True,
    )
    print(assessment.to_dict())

    # 2. Historical analytics & multi-format reporting
    report_md = service.export_health_report("patient_01", fmt="markdown")
    alert_report = service.get_alert_report("patient_01")

    # 3. Simulated live monitoring
    live_readings = service.simulate_live_monitoring(count=3, seed=42)

    # 4. SHAP explainability: individual contributions, waterfall plot & global rankings
    explanation = service.explain_patient(
        age=55,
        sex=1,
        blood_pressure=150,
        cholesterol=260,
        heart_rate=145,
        exang=1,
        oldpeak=2.5,
        include_waterfall_image=True,
    )
    print(explanation.summary_text)
    rankings = service.get_shap_importance_rankings()
    print(rankings.to_dict())

    # 5. Wearable analytics from JSON or CSV (completeness, rolling averages, daily/weekly trends, anomalies)
    # analytics = service.compute_wearable_analytics("path/to/wearable.json")
    # batch = service.analyze_wearable_csv("path/to/wearable.csv")
```

## Agensi Skill Mapping

`CardynexService.list_capabilities()` exposes the 14 core tool boundaries ready for Agensi skill registration:

| Capability | Method | Output |
|---|---|---|
| Wearable risk checkup (7 vitals — Balanced LR) | `assess_patient(...)` | `RiskAssessment` |
| Full clinical risk checkup (13 features — Soft-Voting Ensemble) | `assess_clinical_patient(...)` | `RiskAssessment` |
| Live telemetry simulation | `simulate_live_monitoring(...)` | `List[RiskAssessment]` |
| Batch wearable CSV analysis | `analyze_wearable_csv(...)` | `WearableBatchResult` |
| Batch wearable JSON analysis | `analyze_wearable_json(...)` | `WearableBatchResult` |
| Wearable analytics (rolling, trends, anomalies, completeness) | `compute_wearable_analytics(...)` | `WearableAnalyticsReport` |
| Health analytics & reports | `get_health_report(...)` / `export_health_report(...)` | `HealthReport` / JSON, CSV, Markdown |
| Downloadable PDF reports (ReportLab) | `generate_pdf_report(...)` | `PdfReportResult` (file + base64) |
| Alert analytics & safety | `get_alert_report(...)` / `export_alert_report_csv(...)` | `AlertReport` / CSV |
| AI wellness guidance | `ask_health_assistant(...)` | `AssistantResponse` |
| ML training & evaluation | `train_and_evaluate(...)` | `TrainingPipelineResult` |
| Clinical CV, calibration & leakage audit | `validate_models(...)` / `check_data_leakage(...)` | `ModelValidationReport` / `DataLeakageReport` |
| SHAP individual explanation & waterfall | `explain_patient(...)` / `render_waterfall_plot(...)` | `IndividualExplanation` / `WaterfallPlotData` |
| Global SHAP importance rankings | `get_shap_importance_rankings(...)` | `GlobalShapReport` |

## Data Privacy by Design

- **In-Memory Processing by Default**: `CardynexService()` and `HealthRepository()` default to SQLite `:memory:` (`db_path=":memory:"`) with `persist=False` on assessments and in-memory bytes/base64 outputs on PDF/plot exports — zero patient data is written to disk unless explicitly opted in.
- **External API Calls Disabled by Default**: `HealthAssistantEngine` and `CardynexService` default to `allow_external_api=False`, preventing any patient metrics from being sent to third-party LLM endpoints unless explicitly enabled (`allow_external_api=True`).
- **Sensitive Data Log Redaction**: `cardynex_core/privacy.py` automatically attaches `SensitiveDataFilter` to all `cardynex_core` loggers on import, scrubbing credentials (Bearer tokens, API keys, passwords), PII (emails, usernames, patient IDs), and clinical PHI (heart rate, blood pressure, cholesterol, risk scores) from log messages and error strings.

## Running Tests

```bash
python -m unittest discover -s tests -v
```
