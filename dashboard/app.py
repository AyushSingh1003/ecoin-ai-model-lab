"""ECOIN AI Model Lab — Interactive Streamlit Dashboard."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from classification.models import RuleBasedBillingClassifier, TabularBillingClassifier
from estimation.models import HybridBillEstimator, MLBillEstimator
from evaluation.live_audit import compare_live_app_vs_truth
from extraction.clinical_parser import extract_clinical_fields
from extraction.pdf_ocr import extract_pdf_pages
from features.case_features import enrich_leakage_free_features
from pricing_engine.calculator import calculate_deterministic_bill, load_billing_rules
from pricing_engine.tariff_loader import load_tariff_directory
from retrieval.case_retriever import HistoricalCaseRetriever
from training.run_experiments import run_bill_estimation_experiment

st.set_page_config(page_title="ECOIN AI Model Lab", layout="wide")
st.title("ECOIN AI Model Development & Fine-Tuning Lab")
st.caption("Isolated model development, deterministic pricing, evaluation & error analysis workspace.")

METADATA_PATH = Path("models/artifacts/latest_metadata.json")
CASES_CSV = Path("data/processed/cases_local.csv")
TARIFF_DIR = Path("data/raw/tariffs")
FALLBACK_TARIFF = Path("data/templates/hospital_pricing_master_template.csv")
RULES_PATH = Path("data/templates/billing_rules_template.json")
P1_REPORT = Path("reports/phase1_local_pymupdf_report.json")
EXCEL_REPORT = Path("reports/ecoin_evaluation_report.xlsx")
MGMT_REPORT = Path("reports/management_summary.md")


def _load_json(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Live App vs Real Bill Audit", "Patient Case Testing", "Model Training", "Error Analysis", "Reports"],
)

metadata = _load_json(METADATA_PATH)
p1_stats = _load_json(P1_REPORT)

if page == "Dashboard":
    st.header("Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Local PDFs Audited", p1_stats.get("total_pdf_files", 0))
    col2.metric("Valid Positive Bills", metadata.get("n_total_positive_final_invoice", 0))
    best_model = metadata.get("best_estimation_model", "N/A")
    best_mae = metadata.get("estimation_metrics", {}).get(best_model, {}).get("mae_inr")
    col3.metric("Best Test MAE (INR)", f"INR {best_mae:,.0f}" if best_mae else "Not trained")
    col4.metric("Model Version", metadata.get("model_version", "N/A"))

    st.subheader("Model Performance Comparison (Held-out Test Set)")
    est_metrics = metadata.get("estimation_metrics") or {}
    if est_metrics:
        est_df = pd.DataFrame.from_dict(est_metrics, orient="index")
        st.dataframe(est_df, use_container_width=True)
        st.bar_chart(est_df["mae_inr"])
    else:
        st.info("Run training in the 'Model Training' tab to populate estimation metrics.")

    cls_metrics = metadata.get("classification_metrics") or {}
    if cls_metrics:
        st.subheader("Package vs Open Bill Classification")
        st.dataframe(pd.DataFrame.from_dict(cls_metrics, orient="index"), use_container_width=True)
    else:
        st.warning(
            "Verified `package_billing` vs `open_billing` ground-truth labels are not yet loaded; "
            "upload labeled cases to evaluate classification accuracy."
        )

elif page == "Live App vs Real Bill Audit":
    st.header("Live App (`hospital.fftp.in`) vs Real Hospital Final Bill Audit")
    st.caption(
        "Compare your live website's predictions (`hp_panel_admission.ai_result`: Package vs Open Bill & Estimate ₹) "
        "against actual verified hospital final bills matched by `admission_id`."
    )
    uploaded_live = st.file_uploader(
        "Upload `hp_panel_admission` export (CSV or JSON) or `live_cases_export_template.csv`",
        type=["csv", "json"],
    )
    default_live_path = Path("data/external_evaluation/live_cases_export.csv")
    live_path_to_use: Path | None = None
    tmp_live: Path | None = None
    if uploaded_live is not None:
        suffix = ".json" if uploaded_live.name.lower().endswith(".json") else ".csv"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(uploaded_live.read())
            tmp_live = Path(tf.name)
            live_path_to_use = tmp_live
    elif default_live_path.exists():
        live_path_to_use = default_live_path
        st.info(f"Using `{default_live_path}`")

    if live_path_to_use is not None:
        try:
            audit = compare_live_app_vs_truth(
                live_path_to_use,
                processed_jsonl_path=Path("data/processed/cases_local.jsonl"),
            )
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Live Rows Loaded", audit.get("live_rows_loaded", 0))
            c2.metric("Matched by Admission ID", audit.get("matched_cases", 0))
            c3.metric("Comparable Final Bills", audit.get("comparable_amount_cases", 0))
            est_m = audit.get("estimation_metrics") or {}
            c4.metric(
                "Live App MAE (INR)",
                f"INR {est_m['mae_inr']:,.0f}" if est_m.get("mae_inr") is not None else "N/A",
            )
            if est_m.get("n_samples", 0) > 0:
                st.subheader("Live App Estimate vs Actual Final Bill Metrics")
                st.json(est_m)
            cls_m = audit.get("classification_metrics") or {}
            if cls_m.get("n_samples", 0) > 0:
                st.subheader("Live App Package vs Open Bill Accuracy")
                st.json(cls_m)
            if audit.get("comparison_rows"):
                st.subheader("Per-Case Comparison (Masked IDs)")
                st.dataframe(pd.DataFrame(audit["comparison_rows"]), use_container_width=True)
        finally:
            if tmp_live is not None:
                tmp_live.unlink(missing_ok=True)
    else:
        st.warning(
            "No live `hp_panel_admission` export found yet. Upload a CSV/JSON export containing "
            "`admission_id` (or `id`) and `ai_result` above, or save it to `data/external_evaluation/live_cases_export.csv`."
        )

elif page == "Patient Case Testing":
    st.header("Patient Case Testing")
    catalog = load_tariff_directory(TARIFF_DIR, fallback_csv=FALLBACK_TARIFF)
    rules = load_billing_rules(RULES_PATH)

    mode = st.radio("Input Mode", ["Structured Case Entry", "Upload Patient PDF"])
    row_data: Dict[str, Any] = {}
    missing_fields: list[str] = []

    if mode == "Upload Patient PDF":
        uploaded = st.file_uploader("Upload patient clinical/billing PDF", type=["pdf"])
        enable_ocr = st.checkbox("Enable offline RapidOCR for scanned pages", value=True)
        if uploaded is not None:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(uploaded.read())
                tmp_path = Path(tmp.name)
            try:
                pages = extract_pdf_pages(tmp_path, max_pages=8, enable_ocr=enable_ocr, redact_pii=True)
            finally:
                tmp_path.unlink(missing_ok=True)
            full_text = "\n".join(p.text for p in pages if p.text)
            fields, confs, missing_fields = extract_clinical_fields(full_text)
            st.success(f"Processed {len(pages)} pages (text={sum(p.method=='pymupdf_text' for p in pages)}, ocr={sum(p.method=='rapidocr' for p in pages)}).")
            row_data = {
                "case_uid": "UI_PDF",
                "diagnosis": fields.diagnosis or "",
                "proposed_procedure": fields.proposed_procedure or "",
                "procedures_joined": " | ".join(fields.procedures),
                "num_procedures": len(fields.procedures),
                "treatment_plan": fields.treatment_plan or "unknown",
                "approach": fields.approach or "unknown",
                "ward_room": fields.ward_room,
                "expected_stay_days": fields.expected_stay_days or 2.0,
                "icu_days": fields.icu_days or 0.0,
                "num_comorbidities": len(fields.comorbidities),
                "comorbidities_joined": ",".join(fields.comorbidities),
                "complication_flag": int(fields.complication_flag),
                "redo_surgery_flag": int(fields.redo_surgery_flag),
                "emergency_flag": int(fields.emergency_flag),
                "insurer_name": fields.insurer_name or "",
                "tpa_name": fields.tpa_name or "",
            }
            st.json(fields.model_dump())
    else:
        c1, c2 = st.columns(2)
        diag = c1.text_input("Diagnosis", "Symptomatic Cholelithiasis")
        proc = c2.text_input("Proposed Procedure", "Laparoscopic Cholecystectomy")
        insurer = c1.text_input("Insurer / TPA", "Bajaj Allianz")
        room = c2.selectbox("Ward / Room", ["multi_sharing", "twin_sharing", "single_ac", "deluxe_ac", "icu", "unknown"], index=1)
        stay = c1.number_input("Expected Stay (days)", min_value=1, max_value=90, value=2)
        icu = c2.number_input("ICU Days", min_value=0, max_value=60, value=0)
        comp = c1.checkbox("Complication / Critical Care")
        redo = c2.checkbox("Redo / Revision Surgery")
        row_data = {
            "case_uid": "UI_MANUAL",
            "diagnosis": diag,
            "proposed_procedure": proc,
            "procedures_joined": proc,
            "num_procedures": 1 if proc.strip() else 0,
            "treatment_plan": "surgical",
            "approach": "laparoscopic" if "lap" in proc.lower() else "unknown",
            "ward_room": room,
            "expected_stay_days": float(stay),
            "icu_days": float(icu),
            "num_comorbidities": 0,
            "comorbidities_joined": "",
            "complication_flag": int(comp),
            "redo_surgery_flag": int(redo),
            "emergency_flag": 0,
            "insurer_name": insurer,
            "tpa_name": "",
        }
        if not diag.strip():
            missing_fields.append("diagnosis")
        if not proc.strip():
            missing_fields.append("proposed_procedure")

    if row_data and st.button("Run Prediction & Bill Estimate"):
        feat_df = enrich_leakage_free_features(pd.DataFrame([row_data]), catalog=catalog)
        feat_row = feat_df.iloc[0]

        cls_path = Path("models/artifacts/classifier_xgboost.joblib")
        if cls_path.exists():
            clf = TabularBillingClassifier.load(cls_path)
            cls_res = clf.explain_row(feat_row, clf.predict_proba(feat_df)[0])
        else:
            cls_res = RuleBasedBillingClassifier().predict_row(feat_row)

        st.subheader("1. Billing Mode Prediction")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Mode", cls_res.predicted_mode)
        m2.metric("Confidence", f"{cls_res.confidence:.1%}")
        m3.metric("Human Review Needed", "YES" if (cls_res.needs_human_review or missing_fields) else "NO")
        st.write("**Contributing Factors:**", cls_res.contributing_factors)
        if missing_fields or cls_res.review_reasons:
            st.warning(f"Warnings: {missing_fields + cls_res.review_reasons}")

        st.subheader("2. Bill Estimation & Deterministic Pricing")
        xgb_path = Path("models/artifacts/bill_xgboost.joblib")
        if xgb_path.exists() and CASES_CSV.exists():
            est = MLBillEstimator.load(xgb_path)
            train_df = enrich_leakage_free_features(pd.read_csv(CASES_CSV), catalog=catalog)
            train_df = train_df[train_df["split"] == "train"]
            ret = HistoricalCaseRetriever().fit(train_df)
            hybrid = HybridBillEstimator(est, ret, catalog, rules=rules)
            out = hybrid.estimate_row(feat_row, billing_mode=cls_res.predicted_mode)
            st.metric("Estimated Final Invoice (INR)", f"INR {out.predicted_amount_inr:,.2f}")
            st.write("**Pricing Status:**", out.pricing_status)
            st.write("**Explanations:**", out.explanations)
            if out.pricing_details and out.pricing_details.lines:
                st.dataframe(pd.DataFrame([ln.model_dump() for ln in out.pricing_details.lines]))
            if out.pricing_details and out.pricing_details.missing_prices:
                st.warning(f"Missing rate-card prices: {out.pricing_details.missing_prices}")
            if out.similar_cases:
                st.subheader("3. Similar Historical Cases (Train Set Only)")
                st.dataframe(pd.DataFrame([vars(c) for c in out.similar_cases]))
        else:
            det = calculate_deterministic_bill(
                catalog,
                procedures=[row_data.get("proposed_procedure", "")],
                room_category=row_data.get("ward_room", "twin_sharing"),
                stay_days=float(row_data.get("expected_stay_days", 2.0)),
                icu_days=float(row_data.get("icu_days", 0.0)),
                insurer_name=row_data.get("insurer_name", ""),
                billing_mode=cls_res.predicted_mode,
                rules=rules,
            )
            st.metric("Deterministic Rate-Card Total (INR)", f"INR {det.total_inr:,.2f}")
            st.write("**Explanations:**", det.explanations)

elif page == "Model Training":
    st.header("Training & Experiment Tracking")
    csv_input = st.text_input("Processed Cases CSV", str(CASES_CSV))
    if st.button("Run Baseline vs ML Experiment"):
        with st.spinner("Training models and logging to MLflow..."):
            res = run_bill_estimation_experiment(
                cases_csv=Path(csv_input),
                tariff_dir=TARIFF_DIR,
                models_out_dir=Path("models/artifacts"),
                reports_out_dir=Path("reports"),
            )
        st.success(f"Completed run {res['model_version']}. Best model: {res['best_estimation_model']}")
        st.dataframe(pd.DataFrame.from_dict(res["estimation_metrics"], orient="index"))

elif page == "Error Analysis":
    st.header("Error Analysis")
    err = metadata.get("error_summary") or {}
    if not err:
        st.info("No error analysis available yet.")
    else:
        st.subheader("Recurring Error Patterns & Suggestions")
        for p in err.get("patterns", []):
            st.write(f"- {p}")
        for s in err.get("suggestions", []):
            st.info(s)
        st.subheader("Largest Held-out Bill Estimation Errors")
        largest = err.get("largest_errors") or []
        if largest:
            st.dataframe(pd.DataFrame(largest), use_container_width=True)

elif page == "Reports":
    st.header("Management & Excel Reports")
    if EXCEL_REPORT.exists():
        st.download_button(
            "Download Evaluation Workbook (.xlsx)",
            data=EXCEL_REPORT.read_bytes(),
            file_name="ecoin_evaluation_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    if MGMT_REPORT.exists():
        st.markdown(MGMT_REPORT.read_text(encoding="utf-8"))
