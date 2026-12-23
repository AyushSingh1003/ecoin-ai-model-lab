"""FastAPI model-serving and PDF evaluation API (isolated from production ECOIN)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel, Field

from classification.models import RuleBasedBillingClassifier, TabularBillingClassifier
from estimation.models import HybridBillEstimator, MLBillEstimator
from extraction.clinical_parser import extract_clinical_fields
from extraction.pdf_ocr import extract_pdf_pages
from features.case_features import enrich_leakage_free_features
from pricing_engine.calculator import load_billing_rules
from pricing_engine.tariff_loader import TariffCatalog, load_tariff_directory
from retrieval.case_retriever import HistoricalCaseRetriever
from utils.privacy import mask_identifier

MODELS_DIR = Path("models/artifacts")
TARIFF_DIR = Path("data/raw/tariffs")
FALLBACK_TARIFF_CSV = Path("data/templates/hospital_pricing_master_template.csv")
RULES_JSON = Path("data/templates/billing_rules_template.json")
PROCESSED_CSV = Path("data/processed/cases_local.csv")


class CasePredictRequest(BaseModel):
    """Structured patient/case payload for billing mode and bill estimation."""

    case_id: Optional[str] = "API_CASE"
    diagnosis: str = ""
    proposed_procedure: str = ""
    procedures: List[str] = Field(default_factory=list)
    treatment_plan: str = "surgical"
    approach: str = "unknown"
    ward_room: str = "twin_sharing"
    expected_stay_days: Optional[float] = 2.0
    icu_days: float = 0.0
    comorbidities: List[str] = Field(default_factory=list)
    complication_flag: bool = False
    redo_surgery_flag: bool = False
    emergency_flag: bool = False
    insurer_name: str = ""
    tpa_name: str = ""
    sum_insured_inr: Optional[float] = None
    target_amount_type: Literal["initial_estimate", "preauthorisation_amount", "final_invoice"] = "final_invoice"


class ServiceBundle:
    """Lazy-loaded catalog, models, and retriever."""

    def __init__(self) -> None:
        self.catalog: Optional[TariffCatalog] = None
        self.rules: Dict[str, Any] = {}
        self.xgb_est: Optional[MLBillEstimator] = None
        self.cls_model: Optional[TabularBillingClassifier] = None
        self.rule_clf = RuleBasedBillingClassifier()
        self.retriever = HistoricalCaseRetriever()
        self.metadata: Dict[str, Any] = {}

    def ensure_loaded(self) -> None:
        if self.catalog is None:
            self.catalog = load_tariff_directory(TARIFF_DIR, fallback_csv=FALLBACK_TARIFF_CSV)
            self.rules = load_billing_rules(RULES_JSON)
        meta_path = MODELS_DIR / "latest_metadata.json"
        if meta_path.exists() and not self.metadata:
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        xgb_path = MODELS_DIR / "bill_xgboost.joblib"
        if xgb_path.exists() and self.xgb_est is None:
            self.xgb_est = MLBillEstimator.load(xgb_path)
        cls_path = MODELS_DIR / "classifier_xgboost.joblib"
        if cls_path.exists() and self.cls_model is None:
            self.cls_model = TabularBillingClassifier.load(cls_path)
        if PROCESSED_CSV.exists() and self.retriever.index_df is None:
            df = pd.read_csv(PROCESSED_CSV)
            train_df = enrich_leakage_free_features(df[df["split"] == "train"], catalog=self.catalog)
            if len(train_df) > 0:
                self.retriever.fit(train_df)


bundle = ServiceBundle()
app = FastAPI(title="ECOIN AI Model Lab API", version="0.1.0")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "ecoin-ai-model-lab"}


@app.get("/models/metadata")
def model_metadata() -> Dict[str, Any]:
    bundle.ensure_loaded()
    return bundle.metadata or {"status": "no_trained_models_found"}


def _predict_from_row(raw_row: Dict[str, Any], missing_fields: List[str]) -> Dict[str, Any]:
    bundle.ensure_loaded()
    assert bundle.catalog is not None

    df = enrich_leakage_free_features(pd.DataFrame([raw_row]), catalog=bundle.catalog)
    feat_row = df.iloc[0]

    # 1. Classification (use trained ML classifier if available, else rule baseline)
    if bundle.cls_model is not None:
        probs = bundle.cls_model.predict_proba(df)[0]
        cls_pred = bundle.cls_model.explain_row(feat_row, probs)
        cls_source = f"ml_{bundle.cls_model.model_type}"
    else:
        cls_pred = bundle.rule_clf.predict_row(feat_row)
        cls_source = "rule_baseline"

    review_reasons = list(cls_pred.review_reasons)
    for mf in missing_fields:
        msg = f"Missing input field: {mf}"
        if msg not in review_reasons:
            review_reasons.append(msg)

    # 2. Estimation & Deterministic Pricing
    if bundle.xgb_est is not None:
        hybrid = HybridBillEstimator(bundle.xgb_est, bundle.retriever, bundle.catalog, rules=bundle.rules)
        est_out = hybrid.estimate_row(feat_row, billing_mode=cls_pred.predicted_mode)
        est_payload: Dict[str, Any] = {
            "target_amount_type": est_out.target_amount_type,
            "predicted_amount_inr": est_out.predicted_amount_inr,
            "deterministic_amount_inr": est_out.deterministic_amount_inr,
            "retrieval_median_inr": est_out.retrieval_median_inr,
            "pricing_status": est_out.pricing_status,
            "missing_prices": est_out.pricing_details.missing_prices if est_out.pricing_details else [],
            "pricing_lines": [ln.model_dump() for ln in est_out.pricing_details.lines] if est_out.pricing_details else [],
            "explanations": est_out.explanation,
            "similar_cases": [
                {
                    "case_uid": c.case_uid,
                    "similarity_score": c.similarity_score,
                    "verified_amount_inr": c.verified_amount_inr,
                    "ward_room": c.ward_room,
                    "insurer_name": c.insurer_name,
                    "proposed_procedure": c.proposed_procedure,
                    "reasons": c.reasons,
                }
                for c in est_out.similar_cases
            ],
        }
    else:
        from pricing_engine.calculator import calculate_deterministic_bill

        procs = [p for p in str(raw_row.get("procedures_joined") or "").split("|") if p.strip()]
        det = calculate_deterministic_bill(
            catalog=bundle.catalog,
            procedures=procs or ([raw_row["proposed_procedure"]] if raw_row.get("proposed_procedure") else []),
            room_category=str(raw_row.get("ward_room") or "twin_sharing"),
            stay_days=float(raw_row.get("expected_stay_days") or 2.0),
            icu_days=float(raw_row.get("icu_days") or 0.0),
            insurer_name=str(raw_row.get("insurer_name") or ""),
            tpa_name=str(raw_row.get("tpa_name") or ""),
            billing_mode=cls_pred.predicted_mode,
            rules=bundle.rules,
        )
        est_payload = {
            "target_amount_type": raw_row.get("target_amount_type", "final_invoice"),
            "predicted_amount_inr": det.total_inr,
            "deterministic_amount_inr": det.total_inr,
            "retrieval_median_inr": None,
            "pricing_status": det.pricing_status,
            "missing_prices": det.missing_prices,
            "pricing_lines": [ln.model_dump() for ln in det.lines],
            "explanations": det.explanations,
            "similar_cases": [],
        }

    return {
        "case_uid": mask_identifier(raw_row.get("case_uid"), prefix="CASE"),
        "classification": {
            "predicted_mode": cls_pred.predicted_mode,
            "confidence": cls_pred.confidence,
            "probabilities": cls_pred.probabilities,
            "source": cls_source,
            "contributing_factors": cls_pred.contributing_factors,
            "needs_human_review": bool(review_reasons) or cls_pred.needs_human_review,
            "review_reasons": review_reasons,
        },
        "estimation": est_payload,
        "missing_fields": missing_fields,
    }


@app.post("/predict/case")
def predict_case(req: CasePredictRequest) -> Dict[str, Any]:
    procs = req.procedures or ([req.proposed_procedure] if req.proposed_procedure else [])
    missing: List[str] = []
    if not req.diagnosis.strip():
        missing.append("diagnosis")
    if not procs:
        missing.append("proposed_procedure")
    if req.ward_room == "unknown":
        missing.append("ward_room")
    if not req.insurer_name.strip() and not req.tpa_name.strip():
        missing.append("insurer_or_tpa")

    row = {
        "case_uid": req.case_id or "API_CASE",
        "diagnosis": req.diagnosis,
        "proposed_procedure": req.proposed_procedure or (procs[0] if procs else ""),
        "procedures_joined": " | ".join(procs),
        "num_procedures": len(procs),
        "treatment_plan": req.treatment_plan,
        "approach": req.approach,
        "ward_room": req.ward_room,
        "expected_stay_days": req.expected_stay_days,
        "actual_stay_days": req.expected_stay_days,
        "icu_days": req.icu_days,
        "num_comorbidities": len(req.comorbidities),
        "comorbidities_joined": ",".join(req.comorbidities),
        "complication_flag": int(req.complication_flag),
        "redo_surgery_flag": int(req.redo_surgery_flag),
        "emergency_flag": int(req.emergency_flag),
        "insurer_name": req.insurer_name,
        "tpa_name": req.tpa_name,
        "sum_insured_inr": req.sum_insured_inr,
        "target_amount_type": req.target_amount_type,
    }
    return _predict_from_row(row, missing_fields=missing)


@app.post("/predict/pdf")
async def predict_pdf(file: UploadFile = File(...), enable_ocr: bool = True) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        pages = extract_pdf_pages(tmp_path, max_pages=10, enable_ocr=enable_ocr, redact_pii=True)
    finally:
        tmp_path.unlink(missing_ok=True)

    full_text = "\n".join(p.text for p in pages if p.text)
    fields, confs, missing = extract_clinical_fields(full_text)
    row = {
        "case_uid": mask_identifier(file.filename or "upload", prefix="PDF"),
        "diagnosis": fields.diagnosis or "",
        "proposed_procedure": fields.proposed_procedure or "",
        "procedures_joined": " | ".join(fields.procedures),
        "num_procedures": len(fields.procedures),
        "treatment_plan": fields.treatment_plan or "unknown",
        "approach": fields.approach or "unknown",
        "ward_room": fields.ward_room,
        "expected_stay_days": fields.expected_stay_days,
        "actual_stay_days": fields.actual_stay_days,
        "icu_days": fields.icu_days or 0.0,
        "num_comorbidities": len(fields.comorbidities),
        "comorbidities_joined": ",".join(fields.comorbidities),
        "complication_flag": int(fields.complication_flag),
        "redo_surgery_flag": int(fields.redo_surgery_flag),
        "emergency_flag": int(fields.emergency_flag),
        "insurer_name": fields.insurer_name or "",
        "tpa_name": fields.tpa_name or "",
        "sum_insured_inr": fields.sum_insured_inr,
        "target_amount_type": "final_invoice",
    }
    res = _predict_from_row(row, missing_fields=missing)
    res["extraction"] = {
        "pages_processed": len(pages),
        "text_pages": sum(1 for p in pages if p.method == "pymupdf_text"),
        "ocr_pages": sum(1 for p in pages if p.method in ("rapidocr", "pytesseract")),
        "field_confidences": confs,
        "extracted_amounts": {
            "initial_estimate_inr": fields.initial_estimate_inr,
            "preauth_approved_inr": fields.preauth_approved_inr,
            "final_invoice_inr": fields.final_invoice_inr,
        },
    }
    return res
