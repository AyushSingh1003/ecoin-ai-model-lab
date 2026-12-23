"""Validated Pydantic v2 schemas for Phase 2 document extraction and case representation."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


AmountType = Literal["initial_estimate", "preauthorisation_amount", "final_invoice", "unknown"]
BillingMode = Literal["package_billing", "open_billing", "unknown"]
RoomCategory = Literal["multi_sharing", "twin_sharing", "single_ac", "deluxe_ac", "icu", "unknown"]


class PageExtractionRecord(BaseModel):
    """Per-page text and OCR provenance."""

    page_number: int
    method: Literal["pymupdf_text", "rapidocr", "pytesseract", "failed"]
    char_count: int = 0
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    text: str = ""


class OperationLineItem(BaseModel):
    """Itemised charge line extracted from a hospital bill or truth record."""

    service: str
    rate: Optional[float] = None
    qty: Optional[float] = None
    price: Optional[float] = None


class ExtractedClinicalFields(BaseModel):
    """Structured clinical and billing attributes extracted from a case bundle."""

    diagnosis: Optional[str] = None
    proposed_procedure: Optional[str] = None
    procedures: List[str] = Field(default_factory=list)
    treatment_plan: Optional[str] = None  # surgical | medical_management | conservative
    specialty: Optional[str] = None
    approach: Optional[str] = None  # laparoscopic | open | endoscopic | robotic | unknown
    ward_room: RoomCategory = "unknown"
    expected_stay_days: Optional[float] = None
    actual_stay_days: Optional[float] = None
    icu_days: Optional[float] = None
    comorbidities: List[str] = Field(default_factory=list)
    complication_flag: bool = False
    redo_surgery_flag: bool = False
    emergency_flag: bool = False
    insurer_name: Optional[str] = None
    tpa_name: Optional[str] = None
    sum_insured_inr: Optional[float] = None
    room_limit_inr: Optional[float] = None
    initial_estimate_inr: Optional[float] = None
    preauth_approved_inr: Optional[float] = None
    final_invoice_inr: Optional[float] = None
    surgical_subtotal_inr: Optional[float] = None
    operation_lines: List[OperationLineItem] = Field(default_factory=list)


class ExtractedCaseRecord(BaseModel):
    """Complete anonymized case record preserving source traceability and missing-field flags."""

    case_uid: str
    admission_id_masked: Optional[str] = None
    source_files: List[str] = Field(default_factory=list)
    source_sha256s: List[str] = Field(default_factory=list)
    ocr_pages_count: int = 0
    text_pages_count: int = 0
    extraction_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    missing_fields: List[str] = Field(default_factory=list)
    field_confidences: Dict[str, float] = Field(default_factory=dict)
    fields: ExtractedClinicalFields = Field(default_factory=ExtractedClinicalFields)
    verified_billing_mode: BillingMode = "unknown"
    billing_mode_source: str = "unlabeled"
    amount_type: AmountType = "unknown"
    verified_amount_inr: Optional[float] = None
