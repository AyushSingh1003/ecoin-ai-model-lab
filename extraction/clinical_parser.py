"""Structured clinical and billing field extraction from OCR/PDF text."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from extraction.schemas import ExtractedClinicalFields, RoomCategory

_DIAGNOSIS_RE = re.compile(
    r"(?:final\s+diagnosis|provisional\s+diagnosis|diagnosis|clinical\s+impression)\s*[:\-]\s*([^\n]{3,160})",
    re.IGNORECASE,
)
_PROCEDURE_RE = re.compile(
    r"(?:proposed\s+procedure|name\s+of\s+(?:surgery|procedure)|procedure\s+performed|surgery|operative\s+procedure)\s*[:\-]\s*([^\n]{3,160})",
    re.IGNORECASE,
)
_LOS_RE = re.compile(
    r"(?:expected\s+days\s+of\s+stay|length\s+of\s+stay|los|duration\s+of\s+stay)\s*[:\-]?\s*(\d{1,3})\s*(?:days|day)?",
    re.IGNORECASE,
)
_ICU_DAYS_RE = re.compile(
    r"(?:icu\s*(?:stay|days)|days\s+in\s+icu)\s*[:\-]?\s*(\d{1,3})",
    re.IGNORECASE,
)
_SUM_INSURED_RE = re.compile(
    r"(?:sum\s+insured|si\s+limit|coverage\s+limit)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_FINAL_BILL_RE = re.compile(
    r"(?:net\s+bill\s+amount|final\s+bill\s+amount|grand\s+total|total\s+bill(?:\s+amount)?)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_PREAUTH_RE = re.compile(
    r"(?:approved\s+amount|sanctioned\s+amount|pre-?auth(?:orisation|orization)?\s+approved)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_ESTIMATE_RE = re.compile(
    r"(?:estimated\s+(?:cost|amount|bill)|expected\s+cost\s+of\s+hospitalization|total\s+expected\s+cost)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)

_COMORBIDITY_PATTERNS: Dict[str, re.Pattern[str]] = {
    "diabetes": re.compile(r"\b(?:dm|t2dm|diabetes\s*mellitus|diabetic)\b", re.IGNORECASE),
    "hypertension": re.compile(r"\b(?:htn|hypertension|hypertensive)\b", re.IGNORECASE),
    "cardiac_disease": re.compile(r"\b(?:cad|ihd|coronary\s+artery|cabg|ptca|chf|heart\s+failure)\b", re.IGNORECASE),
    "ckd": re.compile(r"\b(?:ckd|chronic\s+kidney|renal\s+failure|dialysis)\b", re.IGNORECASE),
    "copd_asthma": re.compile(r"\b(?:copd|bronchial\s+asthma|respiratory\s+failure)\b", re.IGNORECASE),
    "sepsis": re.compile(r"\b(?:sepsis|septicemia|septic\s+shock)\b", re.IGNORECASE),
}

_INSURER_KEYWORDS: List[Tuple[str, str]] = [
    ("star health", "Star Health"),
    ("bajaj", "Bajaj Allianz"),
    ("tata aig", "TATA AIG"),
    ("icici lombard", "ICICI Lombard"),
    ("icici", "ICICI Lombard"),
    ("hdfc ergo", "HDFC ERGO"),
    ("niva bupa", "Niva Bupa"),
    ("care health", "Care Health"),
    ("aditya birla", "Aditya Birla"),
    ("medi assist", "Medi Assist"),
    ("paramount", "Paramount TPA"),
    ("health india", "HealthIndia TPA"),
    ("fhpl", "FHPL"),
    ("good health", "Good Health TPA"),
    ("chola", "Chola MS"),
    ("reliance", "Reliance General"),
    ("sbi general", "SBI General"),
    ("future generali", "Future Generali"),
    ("liberty", "Liberty General"),
    ("manipal cigna", "ManipalCigna"),
    ("navi", "Navi General"),
    ("universal sompo", "Universal Sompo"),
    ("volo", "Volo TPA"),
    ("ericson", "Ericson TPA"),
]


def _parse_amount(raw: Optional[str]) -> Optional[float]:
    if not raw:
        return None
    cleaned = raw.replace(",", "").strip()
    try:
        val = float(cleaned)
        return val if val > 0 else None
    except ValueError:
        return None


def normalize_room_category(raw_room: Optional[str]) -> RoomCategory:
    """Map free-text ward/room descriptions into canonical ECOIN room categories."""
    if not raw_room:
        return "unknown"
    low = raw_room.lower()
    if any(k in low for k in ("icu", "iccu", "micu", "sicu", "nicu")):
        return "icu"
    if any(k in low for k in ("deluxe", "suite", "super delux")):
        return "deluxe_ac"
    if any(k in low for k in ("twin", "semi-pvt", "semi pvt", "semi private", "semi", "2 bed")):
        return "twin_sharing"
    if any(k in low for k in ("single", "private", "pvt", "special ac")):
        return "single_ac"
    if any(k in low for k in ("multi", "general", "gw", "ward", "economy", "sharing")):
        return "multi_sharing"
    return "unknown"


def compute_stay_days(admission_date: Optional[str], discharge_date: Optional[str]) -> Optional[float]:
    """Compute stay days from ISO or DD/MM/YYYY date strings if both parse cleanly."""
    if not admission_date or not discharge_date:
        return None
    formats = ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d")
    d_adm = d_dis = None
    for fmt in formats:
        if d_adm is None:
            try:
                d_adm = datetime.strptime(admission_date.strip()[:10], fmt)
            except ValueError:
                pass
        if d_dis is None:
            try:
                d_dis = datetime.strptime(discharge_date.strip()[:10], fmt)
            except ValueError:
                pass
    if d_adm and d_dis and d_dis >= d_adm:
        return float(max(1, (d_dis - d_adm).days))
    return None


def extract_clinical_fields(text: str) -> Tuple[ExtractedClinicalFields, Dict[str, float], List[str]]:
    """Extract structured clinical & billing fields from document text without inventing missing values."""
    fields = ExtractedClinicalFields()
    confidences: Dict[str, float] = {}
    low = text.lower()

    if m := _DIAGNOSIS_RE.search(text):
        fields.diagnosis = m.group(1).strip(" .:-")
        confidences["diagnosis"] = 0.80

    if m := _PROCEDURE_RE.search(text):
        proc = m.group(1).strip(" .:-")
        fields.proposed_procedure = proc
        fields.procedures = [proc]
        confidences["proposed_procedure"] = 0.80

    # Approach detection
    if re.search(r"\b(?:laparoscop\w*|lap\.?)\b", low):
        fields.approach = "laparoscopic"
    elif re.search(r"\b(?:endoscop\w*|turp|urs|rirs|pcnl|arthroscop\w*)\b", low):
        fields.approach = "endoscopic"
    elif re.search(r"\b(?:robotic)\b", low):
        fields.approach = "robotic"
    elif re.search(r"\b(?:open\s+surgery|open\s+repair|laparotomy|open\s+reduction)\b", low):
        fields.approach = "open"
    else:
        fields.approach = "unknown"

    # Treatment plan
    if fields.proposed_procedure or re.search(r"\b(?:surgery|operative|ot\s+charges|surgeon|anesthe)\b", low):
        fields.treatment_plan = "surgical"
    elif re.search(r"\b(?:conservative|medical\s+management)\b", low):
        fields.treatment_plan = "medical_management"

    # Room category
    fields.ward_room = normalize_room_category(text)
    if fields.ward_room != "unknown":
        confidences["ward_room"] = 0.75

    # Stay & ICU days
    if m := _LOS_RE.search(text):
        fields.expected_stay_days = float(m.group(1))
        confidences["expected_stay_days"] = 0.75
    if m := _ICU_DAYS_RE.search(text):
        fields.icu_days = float(m.group(1))
        confidences["icu_days"] = 0.75

    # Comorbidities & complexity flags
    comorbs = [name for name, pat in _COMORBIDITY_PATTERNS.items() if pat.search(text)]
    fields.comorbidities = comorbs
    fields.complication_flag = bool(
        re.search(r"\b(?:complication|ventilator|shock|sepsis|septicemia|multi-?organ|icu\s+care)\b", low)
    )
    fields.redo_surgery_flag = bool(re.search(r"\b(?:redo|recurrent|revision\s+surgery|re-?exploration)\b", low))
    fields.emergency_flag = bool(re.search(r"\b(?:emergency\s+admission|emergency\s+surgery)\b", low))

    # Insurer / TPA detection
    for kw, canonical in _INSURER_KEYWORDS:
        if kw in low:
            if "tpa" in canonical.lower() or canonical in {"Medi Assist", "FHPL"}:
                fields.tpa_name = fields.tpa_name or canonical
            else:
                fields.insurer_name = fields.insurer_name or canonical

    # Financial amounts kept strictly separated
    if m := _SUM_INSURED_RE.search(text):
        fields.sum_insured_inr = _parse_amount(m.group(1))
    if m := _ESTIMATE_RE.search(text):
        fields.initial_estimate_inr = _parse_amount(m.group(1))
    if m := _PREAUTH_RE.search(text):
        fields.preauth_approved_inr = _parse_amount(m.group(1))
    if m := _FINAL_BILL_RE.search(text):
        fields.final_invoice_inr = _parse_amount(m.group(1))

    missing: List[str] = []
    if not fields.diagnosis:
        missing.append("diagnosis")
    if not fields.proposed_procedure and fields.treatment_plan != "medical_management":
        missing.append("proposed_procedure")
    if fields.ward_room == "unknown":
        missing.append("ward_room")
    if fields.expected_stay_days is None and fields.actual_stay_days is None:
        missing.append("length_of_stay")
    if not fields.insurer_name and not fields.tpa_name:
        missing.append("insurer_or_tpa")

    return fields, confidences, missing
