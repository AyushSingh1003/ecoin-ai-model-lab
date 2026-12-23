# ECOIN AI Model Development & Fine-Tuning Lab (`ecoin-ai-model-lab`)

Independent ML research, training, deterministic pricing, evaluation, and error-analysis workspace for **ECOIN**.

> **Strict Separation:** This repository never modifies the production ECOIN application (`hospital_ai`), its database, or its live workflows.

## Objectives

1. **Package Billing vs Open Bill Classification** — Predict `package_billing` vs `open_billing` from clinical, procedural, stay, complexity, and policy context with confidence calibration and human-review triggers.
2. **Accurate Bill Estimation & Deterministic Pricing Engine** — Estimate realistic hospital bills while separating `initial_estimate`, `preauthorisation_amount`, and `final_invoice`, backed by an approved hospital pricing master (`hp_master_hospital_price` format) and deterministic rate calculations.
3. **Iterative Historical Learning & Evaluation** — Strict patient/case-level splits, leakage prevention, duplicate/overlap detection against the 115 live evaluation cases, error analysis, and experiment tracking.

## Phased Development Roadmap

- **Phase 1 (Current):** Workspace inspection, dataset structure & OCR audit, label/amount-type verification, overlap checks, and data-quality report.
- **Phase 2:** PDF ingestion, local OCR pipeline, structured JSON schema extraction with confidence & missing-field tracking.
- **Phase 3:** Baseline rule-based & tabular ML classifiers (Logistic Regression, Random Forest, XGBoost) for Package vs Open Bill.
- **Phase 4:** Bill estimation models & deterministic pricing calculation engine + historical case retrieval.
- **Phase 5:** Evaluation harness, calibration, error analysis, and Excel/management reporting.
- **Phase 6:** Fine-tuning experiments (only if baseline error analysis justifies it).
- **Phase 7:** Streamlit evaluation dashboard & standalone FastAPI model-serving layer.

## Privacy & Security Rules

- Real patient PDFs, images, and identifiers are git-ignored (`data/raw/`, `data/processed/`, `data/external_evaluation/`).
- Patient identifiers are masked/hashed (`utils/privacy.py`) in logs and reports.
- Automated tests use strictly synthetic data (`data/synthetic/`).
- Never bypass authentication on Google Drive or `https://hospital.fftp.in/admissions`.

## Quick Start (Phase 1)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ingestion.inspect_dataset --input-dir <path-to-historical-data> --report-out reports/phase1_data_quality_report.md
pytest tests/
```
