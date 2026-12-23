# Phase 6 — LLM Fine-Tuning Justification & Readiness Assessment

**Verdict:** **LLM fine-tuning is NOT justified at this stage.**

## Evidence from Phases 1–5

1. **Sample Size & Label Availability:**
   - Local verified sample contains **96** positive `final_invoice` bills (`58` train / `17` val / `21` test at case level) and **0** explicit `package_billing` vs `open_billing` ground-truth labels.
   - The ~1,741 Google Drive patient folders contain raw PDFs without structured labels, and the ~115 live ECOIN evaluation cases are not yet exported.
2. **Baseline vs Tabular ML Performance:**
   - On the 21 held-out real test cases, `XGBoost` reduced MAE by **65.4%** over the median baseline (**INR 60,351 -> INR 20,875**; **61.9%** within 20%, median APE **14.14%**).
3. **Primary Measured Error Drivers (Not LLM Reasoning):**
   - **OCR gap:** 96.4% of local PDFs are scanned images; cases with `>= 2` missing fields had higher MAE (**INR 21,962** vs **INR 19,108**).
   - **Tariff coverage gap:** Test cases were dominated by GIPSA (`Oriental`, `New India`), `Aditya Birla`, `Royal Sundaram`, and `SBI`, whose Drive rate cards are scanned PDFs rather than parsed `.xlsx` tables.
   - **Amount-type & mode labeling:** `initial_estimate`, `preauthorisation_amount`, and `final_invoice` plus verified `billing_mode` labels must be separated before any supervised fine-tuning.

## Quantitative Gate Criteria Before Exploring Fine-Tuning

Fine-tuning a compact open-weights model (e.g., Qwen/Llama/BERT-clinical via LoRA) will only be triggered when **all** of the following hold:
1. At least **500+** deduplicated, case-level labeled records with verified `billing_mode` and separated `amount_type`.
2. Local OCR (`RapidOCR` / `Tesseract`) has been executed across the Drive corpus so missing clinical fields drop below **15%**.
3. Complete hospital pricing master (`hp_master_hospital_price` + parsed GIPSA/Star/Aditya Birla tariffs) is loaded into `pricing_engine`.
4. Error analysis on held-out tabular/XGBoost baselines demonstrates a **>= 5% F1 or MAE gap** specifically attributable to unstructured clinical narrative nuances (complex comorbidities, multi-procedure bundling, surgical approach ambiguity) rather than missing data or missing rate cards.
