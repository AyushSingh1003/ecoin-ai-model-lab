# Phase 1 Data-Quality & Environment Inspection Report

**Date:** 2026-12-11  
**Scope:** Read-only inspection of the ECOIN workspace (`hospital_ai`), local sample datasets, and Google Drive (`1Gfkbl60ry8HFwlmabPmoyMwYQPGSajAm`). Zero production files or database records were modified. Zero PII is included.

---

## 1. Environment & Tooling Status

| Component | Status | Verified Details |
|---|---|---|
| Production repo (`hospital_ai`) | Untouched | React 19 + CodeIgniter 4 PHP + FastAPI `document-ocr` + MySQL/MariaDB (`hp_*` schema) |
| Model lab (`ecoin-ai-model-lab`) | Ready | Isolated sibling repo with Python `3.12.10` `.venv` (`pymupdf`, `pdfplumber`, `scikit-learn`, `xgboost`, `openpyxl`, `streamlit`, `fastapi`, `mlflow`, `pytest`) |
| Unit tests (`pytest`) | **5 passed** | `tests/test_phase1_inspection.py` + `tests/test_gdrive_sync.py` (0.40s) |
| Google Drive (`gdrive` CLI) | **Connected** | Authenticated and verified read access to `LifeCare Ecoin` (`1Gfkbl60ry8HFwlmabPmoyMwYQPGSajAm`) |
| Insurer `.xlsx` Tariffs | **Downloaded (6 files)** | `BAJAJ.xlsx`, `HealthIndia.xlsx`, `NAVI.xlsx`, `Paramount.xlsx`, `Paramount 2026.xlsx`, `TATA AIG.xlsx` in `data/raw/tariffs/` |
| Local OCR Engine (`tesseract`) | **Not installed** | `tesseract.exe` not found on host; `onnxruntime` is present in `.venv` (can install Tesseract or `rapidocr-onnxruntime` for Phase 2 OCR) |
| Live ECOIN app (~115 cases) | **Auth required** | `https://hospital.fftp.in/admissions` requires authenticated export / credentials |

---

## 2. Google Drive Historical Dataset Inventory (`LifeCare Ecoin`)

Full paginated listing across top-level and month-level folders:

| Year Folder | Month / Category Subfolders | Second-Level Patient / Subfolders | Direct Files (Year + Month Level) | Notes |
|---|---|---|---|---|
| `PT DATA 2024-2025` | 18 | 312 | 46 | Includes monthly folders + `DENIAL PATIENTS LIST`, `Outstanding - POD Copy`, `QUERY REPLY` |
| `PT WISE DATA 25-26` | 14 | 954 | 49 | Includes monthly folders + `TARIFF` (27 insurer rate-card PDFs/XLSX + 1 subfolder) + `MJPJY` |
| `PT WISE DATA 26-27` | 9 | 475 | 11 | Covers April 2026 – November 2026 |
| **Total** | **41** | **1,741** | **106** | **1,741 patient/subfolders** across the 3 fiscal years |

> **Note:** Sample inspection of `MAY 2026` showed raw PDFs inside patient folders (e.g., 4 `.pdf` files per folder, without pre-computed `bill_truth.json` or `billing_mode` labels).

---

## 3. Local Historical Sample Audit (`PyMuPDF` Page-Level Verified)

Inspected `hospital_ai/writable/_drive_dl` (`reports/phase1_local_pymupdf_report.json`) and `hospital_ai/writable/_drive_bill_cmp` (`reports/phase1_bill_cmp_report.json`):

| Metric | `_drive_dl` | `_drive_bill_cmp` | Combined Total |
|---|---|---|---|
| Case folders | 100 | 0 (flat PDFs + JSONs) | 100 folders + 23 flat cases |
| Total PDFs | 606 | 23 | **629** |
| **Zero-byte (corrupt) PDFs** | **98** | 0 | **98 (15.6%)** |
| **Readable PDFs (`%PDF-` valid)** | 508 | 23 | **531 (84.4%)** |
| Selectable-text PDFs (`>=40` chars/page) | 18 (3.5%) | 1 (4.3%) | **19 (3.6%)** |
| **OCR-required / scanned PDFs** | **490 (96.5%)** | **22 (95.7%)** | **512 (96.4%)** |
| Duplicate PDF SHA-256 hashes | 0 | 0 | 0 |
| PNG image files | 97 | 0 | 97 |
| Valid `meta.json` (non-zero) | 92 (8 zero-byte) | 0 | 92 |
| Valid `classification.json` (non-zero) | 70 (5 zero-byte) | 0 | 70 |
| Valid `admission_done.json` | 74 (74 unique IDs) | 0 | 74 |
| **Valid `bill_truth.json` (`amount > 0`)** | **73** (3 zero-byte) | **23** | **96** |
| **Explicit `package` vs `open` labels** | **0** | **0** | **0** |

### Ground-Truth Bill Statistics (Local Sample)
- Across 99 local `bill_truth` files, **96** have valid positive `total_bill_amount` (**INR 33,000** min, **INR 109,427** median, **INR 329,104** max; 3 files are 0-byte empty).
- `operation_lines` (`service`, `rate`, `qty`, `price`), `ward_room`, `insurer_name`, `tpa_name`, and `surgical_subtotal` are present in the majority of non-empty truth records.
- **Amount type:** `bill_truth.json` represents `final_invoice` totals; initial estimates and pre-authorisation approved amounts are not separated in these JSONs.

---

## 4. Insurer Tariff Sheets Discovered in Google Drive (`PT WISE DATA 25-26/TARIFF`)

Six `.xlsx` tariff workbooks were downloaded and schema-inspected (`BAJAJ.xlsx`, `HealthIndia.xlsx`, `NAVI.xlsx`, `Paramount.xlsx`, `Paramount 2026.xlsx`, `TATA AIG.xlsx`), plus 19 insurer PDFs (`Star Health.pdf`, `GIPSA.pdf`, `Aditya Birla.pdf`, `Care Health.pdf`, `ICICI.pdf`, `Medi Assist.pdf`, `Niva Bhupa.pdf`, `SBI.pdf`, etc.) remain available in Drive.

Key verified structures from the `.xlsx` tariffs:
- **Package sheets (`ppn_package`):** PPN code, procedure name, inclusions/exclusions (`L1`–`L4`), and room-tier rates (`General/Multi`, `Twin/Semi-Pvt`, `Single AC`, `Deluxe`, `Suite`).
- **Non-package / grade sheets (`grade_fee` / `open_billing`):** Surgical gradation tables (`Minor Grade 1` through `Supra Major`), room rent + nursing per day, specialist/super-specialist consultation fees, ICU charges, and documented open-billing discounts (e.g., `TATA AIG.xlsx`: *"10% on open billing excluding MCI"*).

---

## 5. Critical Phase 1 Conclusions & Blockers

1. **OCR is mandatory (96.4% scanned PDFs):** Only 19 of 531 readable local PDFs contain selectable text across all pages.
2. **Zero-byte file filtering is mandatory:** 15.6% of local PDFs (98/629) and 16 local JSONs are 0 bytes.
3. **Missing Package vs Open Bill ground-truth labels:** Neither local `bill_truth.json` files nor raw Drive folders store explicit `package_billing` vs `open_billing` labels. Verified labels must come from:
   - Live ECOIN admission exports (`hp_panel_admission.ai_result` staff-locked sheets), **or**
   - Rate-card reconciliation (`operation_lines` / total vs insurer tariff packages) + verified hospital rules.
4. **Overlap prevention:** 74 local folders already carry `admission_id`s in `admission_done.json`, so ID-level deduplication against the 115 live cases is mandatory before reporting external evaluation metrics.
