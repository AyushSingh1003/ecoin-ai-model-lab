"""Synthetic unit tests for Phase 1 ingestion and privacy utilities."""

from __future__ import annotations

import json
from pathlib import Path

from ingestion.inspect_dataset import inspect_dataset
from utils.privacy import anonymize_record, mask_identifier, redact_text_pii


def test_privacy_masking() -> None:
    token_a = mask_identifier("12345", prefix="ADM")
    token_b = mask_identifier("12345", prefix="ADM")
    assert token_a == token_b
    assert "12345" not in token_a

    redacted = redact_text_pii("Aadhaar 1234 5678 9012 PAN ABCDE1234F Mobile 9876543210")
    assert "1234 5678 9012" not in redacted
    assert "ABCDE1234F" not in redacted
    assert "9876543210" not in redacted

    cleaned = anonymize_record({"patient_name": "Synthetic Patient", "diagnosis": "Cholelithiasis"})
    assert cleaned["patient_name"] != "Synthetic Patient"
    assert cleaned["diagnosis"] == "Cholelithiasis"


def test_phase1_inspect_dataset_synthetic(tmp_path: Path) -> None:
    case_dir = tmp_path / "case_001"
    case_dir.mkdir()

    # Valid synthetic PDF with /Font marker
    (case_dir / "doc_valid.pdf").write_bytes(b"%PDF-1.4\n1 0 obj << /Type /Font >> endobj\n%%EOF")
    # Zero-byte corrupt PDF
    (case_dir / "doc_empty.pdf").write_bytes(b"")

    (case_dir / "meta.json").write_text(json.dumps({"folder_id": "F001"}), encoding="utf-8")
    (case_dir / "admission_done.json").write_text(json.dumps({"admission_id": 101}), encoding="utf-8")
    (case_dir / "bill_truth.json").write_text(
        json.dumps({"total_bill_amount": 85000, "amount_type": "final_invoice"}),
        encoding="utf-8",
    )

    ext_csv = tmp_path / "live_cases.csv"
    ext_csv.write_text("admission_id,case_id\n101,LIVE_101\n202,LIVE_202\n", encoding="utf-8")

    summary = inspect_dataset(tmp_path, external_eval_path=ext_csv)
    assert summary.total_case_folders == 1
    assert summary.total_pdf_files == 2
    assert summary.zero_byte_pdfs == 1
    assert summary.readable_pdfs == 1
    assert summary.valid_bill_amount_count == 1
    assert summary.bill_amount_median == 85000
    assert summary.external_eval_cases == 2
    assert summary.verified_id_overlap_count == 1
