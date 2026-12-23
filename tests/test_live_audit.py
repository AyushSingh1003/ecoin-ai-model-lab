"""Synthetic unit tests for Live App (`hp_panel_admission.ai_result`) vs Real Hospital Final Bill audit."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.live_audit import compare_live_app_vs_truth
from utils.privacy import mask_identifier


def test_live_app_vs_truth_audit_synthetic(tmp_path: Path) -> None:
    live_csv = tmp_path / "live_export.csv"
    ai_1 = json.dumps(
        {
            "treatment_adjudication": {
                "billing_mode": "ppn_package",
                "case_complexity": "standard",
                "pricing_room_category": "twin_sharing",
                "pricing_price_slug": "bajaj",
                "pricing_estimate_total": 75000,
            }
        }
    )
    ai_2 = json.dumps(
        {
            "treatment_adjudication": {
                "billing_mode": "open_billing",
                "case_complexity": "complex",
                "pricing_room_category": "single_ac",
                "pricing_price_slug": "star_health",
                "pricing_estimate_total": 120000,
            }
        }
    )
    import csv

    with live_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["admission_id", "status", "verified_billing_mode", "ai_result"])
        writer.writerow(["1001", "approved", "package_billing", ai_1])
        writer.writerow(["1002", "approved", "open_billing", ai_2])

    truth_jsonl = tmp_path / "truth.jsonl"
    truth_jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "case_uid": "CASE_A",
                        "admission_id_masked": mask_identifier("1001", prefix="ADM"),
                        "verified_amount_inr": 80000,
                        "fields": {"ward_room": "twin_sharing", "insurer_name": "Bajaj Allianz"},
                    }
                ),
                json.dumps(
                    {
                        "case_uid": "CASE_B",
                        "admission_id_masked": mask_identifier("1002", prefix="ADM"),
                        "verified_amount_inr": 100000,
                        "fields": {"ward_room": "single_ac", "insurer_name": "Star Health"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = compare_live_app_vs_truth(live_csv, processed_jsonl_path=truth_jsonl)
    assert report["matched_cases"] == 2
    assert report["comparable_amount_cases"] == 2
    assert report["comparable_billing_mode_cases"] == 2
    assert report["classification_metrics"]["accuracy"] == 1.0
    assert report["estimation_metrics"]["mae_inr"] == 12500.0
