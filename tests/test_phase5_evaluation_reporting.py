"""Synthetic unit tests for Phase 5 evaluation metrics, error analysis, and Excel exports."""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd

from evaluation.error_analysis import analyze_classification_errors, analyze_estimation_errors
from evaluation.metrics import evaluate_bill_estimation, evaluate_classification
from reports.exporter import export_evaluation_excel, write_management_summary


def test_classification_and_estimation_metrics() -> None:
    cls_m = evaluate_classification([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.8, 0.9])
    assert cls_m["accuracy"] == 0.75
    assert cls_m["confusion_matrix"] == [[1, 1], [0, 2]]
    assert "ece" in cls_m

    est_m = evaluate_bill_estimation([100000.0, 50000.0], [110000.0, 45000.0])
    assert est_m["mae_inr"] == 7500.0
    assert est_m["mape_pct"] == 10.0
    assert est_m["within_10pct"] == 100.0

    zero_m = evaluate_bill_estimation([0.0, 50000.0], [1000.0, 50000.0])
    assert zero_m["mape_pct"] is None
    assert "omitted" in zero_m["mape_note"]


def test_error_analysis_and_excel_export(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "case_uid": "C1",
                "insurer_name": "Bajaj",
                "ward_room": "twin_sharing",
                "proposed_procedure": "Cholecystectomy",
                "missing_field_count": 0,
                "verified_amount_inr": 80000.0,
                "predicted_amount_inr": 92000.0,
                "y_true": "package_billing",
                "y_pred": "open_billing",
            },
            {
                "case_uid": "C2",
                "insurer_name": "Star",
                "ward_room": "single_ac",
                "proposed_procedure": "Hernia",
                "missing_field_count": 3,
                "verified_amount_inr": 100000.0,
                "predicted_amount_inr": 95000.0,
                "y_true": "open_billing",
                "y_pred": "open_billing",
            },
        ]
    )
    cls_err = analyze_classification_errors(df, "y_true", "y_pred")
    assert cls_err["misclassified_count"] == 1

    est_err = analyze_estimation_errors(df)
    assert est_err["n_cases"] == 2
    assert est_err["largest_errors"][0]["case_uid"] == "C1"

    xlsx_path = tmp_path / "eval.xlsx"
    export_evaluation_excel(
        xlsx_path,
        df,
        {"rule_baseline": {"accuracy": 0.5}},
        {"xgb": {"mae_inr": 8500.0}},
        est_err,
    )
    assert xlsx_path.exists()
    wb = openpyxl.load_workbook(xlsx_path)
    assert "Case_Level_Comparison" in wb.sheetnames
    assert "Estimation_Metrics" in wb.sheetnames
    wb.close()

    md_path = write_management_summary(tmp_path / "summary.md", {"Total": 2}, {}, {"xgb": {"mae_inr": 8500.0}}, est_err)
    assert "ECOIN AI Model Lab" in md_path.read_text(encoding="utf-8")
