"""Tests for structured tabular models (billing mode, surgical grade, stay days)."""

from __future__ import annotations

import pandas as pd

from training.train_structured_models import _infer_approach, build_preprocessor


def test_infer_approach_and_preprocessor_fit() -> None:
    assert _infer_approach("Laparoscopic excision of ovarian cyst") == "lap_endo"
    assert _infer_approach("ORIF of right clavicle fracture") == "open"
    assert _infer_approach("Medical management") == "unknown"

    sample = pd.DataFrame([
        {
            "tpa_slug": "volo",
            "procedures_text": "ovarian cystectomy lap | drainage of pelvic abscess",
            "diagnosis_text": "pelvic abscess with simple ovarian cyst",
            "approach": "lap_endo",
            "comorbidities_text": "none",
            "age": 38.0,
            "ward_room": "deluxe",
            "num_procedures": 2,
            "num_comorbidities": 0,
            "complication_flag": 1,
            "redo_surgery_flag": 0,
            "tariff_match_score": 0.85,
            "has_tariff_match": 1,
        },
        {
            "tpa_slug": "medi_assist",
            "procedures_text": "haemorrhoidectomy | fissurectomy",
            "diagnosis_text": "internal haemorrhoids with fissure",
            "approach": "open",
            "comorbidities_text": "hypertension",
            "age": 42.0,
            "ward_room": "single",
            "num_procedures": 2,
            "num_comorbidities": 1,
            "complication_flag": 0,
            "redo_surgery_flag": 0,
            "tariff_match_score": 0.90,
            "has_tariff_match": 1,
        },
    ])
    prep = build_preprocessor()
    mat = prep.fit_transform(sample)
    assert mat.shape[0] == 2
    assert mat.shape[1] >= 10
