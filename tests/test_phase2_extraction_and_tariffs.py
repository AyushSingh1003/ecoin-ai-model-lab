"""Synthetic unit tests for Phase 2 PDF/OCR extraction, parsing, splitting, and tariff loading."""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pymupdf

from extraction.clinical_parser import compute_stay_days, extract_clinical_fields, normalize_room_category
from extraction.pdf_ocr import extract_pdf_pages
from preprocessing.dataset_builder import patient_level_train_val_test_split
from pricing_engine.tariff_loader import load_csv_tariff_master, load_tariff_directory
import pandas as pd


def test_clinical_parser_extracts_separated_amounts() -> None:
    sample_text = (
        "Provisional Diagnosis: Symptomatic Cholelithiasis\n"
        "Proposed Procedure: Laparoscopic Cholecystectomy\n"
        "Ward / Room: Twin Sharing AC\n"
        "Expected Days of Stay: 2 days\n"
        "Insurer: Bajaj Allianz\n"
        "Estimated Cost: Rs. 75,000\n"
        "Pre-auth Approved: Rs. 70,000\n"
        "Final Bill Amount: Rs. 78,500\n"
        "Comorbidities: Diabetes Mellitus, HTN\n"
    )
    fields, _, missing = extract_clinical_fields(sample_text)
    assert fields.diagnosis == "Symptomatic Cholelithiasis"
    assert fields.proposed_procedure == "Laparoscopic Cholecystectomy"
    assert fields.approach == "laparoscopic"
    assert fields.ward_room == "twin_sharing"
    assert fields.expected_stay_days == 2.0
    assert fields.initial_estimate_inr == 75000.0
    assert fields.preauth_approved_inr == 70000.0
    assert fields.final_invoice_inr == 78500.0
    assert set(fields.comorbidities) == {"diabetes", "hypertension"}
    assert missing == []


def test_stay_days_and_room_normalization() -> None:
    assert normalize_room_category("Semi Pvt AC") == "twin_sharing"
    assert normalize_room_category("General Ward") == "multi_sharing"
    assert normalize_room_category("Deluxe Suite") == "deluxe_ac"
    assert compute_stay_days("2026-05-10", "2026-05-13") == 3.0


def test_pdf_selectable_text_extraction_synthetic(tmp_path: Path) -> None:
    pdf_path = tmp_path / "synthetic_case.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Diagnosis: Acute Appendicitis\nProposed Procedure: Laparoscopic Appendectomy\nRoom: Single AC\n",
    )
    doc.save(pdf_path)
    doc.close()

    pages = extract_pdf_pages(pdf_path, min_chars_per_page=20, enable_ocr=False)
    assert len(pages) == 1
    assert pages[0].method == "pymupdf_text"
    assert "Acute Appendicitis" in pages[0].text


def test_patient_level_split_no_group_leakage() -> None:
    df = pd.DataFrame(
        [
            {"case_uid": f"C{i}", "admission_id_masked": f"ADM_{i // 2}", "x": i}
            for i in range(20)
        ]
    )
    split_df = patient_level_train_val_test_split(df, group_col="admission_id_masked")
    for _, grp in split_df.groupby("admission_id_masked"):
        assert grp["split"].nunique() == 1


def test_tariff_loader_csv_and_xlsx(tmp_path: Path) -> None:
    template_csv = Path("data/templates/hospital_pricing_master_template.csv")
    cat = load_csv_tariff_master(template_csv)
    assert len(cat.items) >= 4
    assert cat.items[0].rate_for_room("twin_sharing") == 75000.0

    # Synthetic XLSX workbook
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Surgical"
    ws.append(["Code", "Procedure Name", "Multi sharing", "Twin Sharing", "Single AC", "Deluxe"])
    ws.append(["PPN_01", "Laparoscopic Hernia Repair", 55000, 65000, 80000, 95000])
    xlsx_path = tmp_path / "synthetic_insurer.xlsx"
    wb.save(xlsx_path)

    loaded = load_tariff_directory(tmp_path)
    assert loaded.source_status == "loaded_from_tariffs"
    assert len(loaded.items) == 1
    assert loaded.items[0].price_slug == "synthetic_insurer"
    assert loaded.items[0].rate_for_room("single_ac") == 80000.0
