"""Tests for Phase 7 FastAPI serving endpoints and Streamlit dashboard syntax."""

from __future__ import annotations

import io
import py_compile
from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from api.server import app


def test_api_health_and_case_prediction() -> None:
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    payload = {
        "case_id": "SYN_TEST_1",
        "diagnosis": "Symptomatic Cholelithiasis",
        "proposed_procedure": "Laparoscopic Cholecystectomy",
        "ward_room": "twin_sharing",
        "expected_stay_days": 2.0,
        "insurer_name": "Bajaj Allianz",
    }
    r_pred = client.post("/predict/case", json=payload)
    assert r_pred.status_code == 200
    data = r_pred.json()
    assert data["classification"]["predicted_mode"] in ("package_billing", "open_billing")
    assert "predicted_amount_inr" in data["estimation"]
    assert "SYN_TEST_1" not in data["case_uid"]


def test_api_pdf_prediction() -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Diagnosis: Inguinal Hernia\nProposed Procedure: Laparoscopic Hernia Repair\nRoom: Twin Sharing\nInsurer: Bajaj Allianz\n",
    )
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()

    client = TestClient(app)
    r_pdf = client.post(
        "/predict/pdf?enable_ocr=false",
        files={"file": ("synthetic_case.pdf", buf.getvalue(), "application/pdf")},
    )
    assert r_pdf.status_code == 200
    body = r_pdf.json()
    assert body["extraction"]["pages_processed"] == 1
    assert body["extraction"]["text_pages"] == 1
    assert body["classification"]["predicted_mode"] in ("package_billing", "open_billing")


def test_dashboard_compiles_cleanly() -> None:
    py_compile.compile(str(Path("dashboard/app.py")), doraise=True)
