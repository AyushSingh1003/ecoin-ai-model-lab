"""Privacy and PII masking utilities for ECOIN AI Model Lab."""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any, Dict

_AADHAAR_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_PHONE_RE = re.compile(r"\b(?:\+91[\s-]?)?[6-9]\d{9}\b")


def get_hash_salt() -> str:
    """Return local salt from environment without hardcoding secrets."""
    return os.environ.get("ECOIN_PII_HASH_SALT", "dev-local-salt-replace-in-env")


def mask_identifier(value: Any, prefix: str = "ID") -> str:
    """Create a deterministic, irreversible short token for an identifier."""
    if value is None:
        return f"{prefix}_MISSING"
    text = str(value).strip()
    if not text:
        return f"{prefix}_MISSING"
    digest = hashlib.sha256(f"{get_hash_salt()}::{text}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def redact_text_pii(text: str) -> str:
    """Mask Aadhaar, PAN, and Indian mobile numbers in diagnostic text."""
    if not text:
        return text
    masked = _AADHAAR_RE.sub("[AADHAAR_REDACTED]", text)
    masked = _PAN_RE.sub("[PAN_REDACTED]", masked)
    masked = _PHONE_RE.sub("[PHONE_REDACTED]", masked)
    return masked


def anonymize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of a case dictionary with direct PII fields masked."""
    pii_keys = {
        "patient_name",
        "name",
        "mobile_no",
        "phone",
        "aadhar_no",
        "aadhaar_no",
        "pan_no",
        "address",
        "dob",
        "date_of_birth",
        "email",
        "attendant_name",
        "attendant_mobile",
        "attendant_address",
    }
    cleaned: Dict[str, Any] = {}
    for key, val in record.items():
        if key.lower() in pii_keys:
            cleaned[key] = mask_identifier(val, prefix=key.upper())
        else:
            cleaned[key] = val
    return cleaned
