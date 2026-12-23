"""Compare live ECOIN application predictions (`hp_panel_admission.ai_result`) vs actual hospital final bills."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from evaluation.error_analysis import analyze_estimation_errors
from evaluation.metrics import evaluate_bill_estimation, evaluate_classification
from utils.privacy import mask_identifier


def _parse_json_maybe(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _canonical_billing_mode(raw_mode: Optional[str]) -> str:
    if not raw_mode:
        return "unknown"
    low = str(raw_mode).strip().lower()
    if low in ("ppn_package", "package", "package_billing"):
        return "package_billing"
    if low in ("open_billing", "open_bill", "open", "grade_fee"):
        return "open_billing"
    if low == "document_bill":
        return "document_bill"
    return low


def load_live_app_export(export_path: Path) -> pd.DataFrame:
    """Load `hp_panel_admission` export (CSV or JSON) or `live_cases_export_template.csv`."""
    rows: List[Dict[str, Any]] = []
    suffix = export_path.suffix.lower()

    if suffix == ".json":
        payload = json.loads(export_path.read_text(encoding="utf-8-sig"))
        raw_records = payload if isinstance(payload, list) else payload.get("rows", payload.get("data", []))
    elif suffix == ".csv":
        with export_path.open("r", encoding="utf-8-sig", newline="") as handle:
            raw_records = list(csv.DictReader(handle))
    else:
        raise ValueError(f"Unsupported live export format: {export_path.suffix}")

    for rec in raw_records:
        adm_id = str(rec.get("admission_id") or rec.get("id") or "").strip()
        if not adm_id:
            continue

        ai_res = _parse_json_maybe(rec.get("ai_result"))
        adj = ai_res.get("treatment_adjudication") if isinstance(ai_res.get("treatment_adjudication"), dict) else ai_res

        raw_mode = adj.get("billing_mode") or rec.get("app_billing_mode") or rec.get("billing_mode")
        app_est = (
            adj.get("pricing_estimate_total")
            or adj.get("pricing_total")
            or rec.get("initial_estimate_inr")
            or rec.get("app_estimate_inr")
        )
        try:
            app_est_num = float(app_est) if app_est not in (None, "") else None
        except (TypeError, ValueError):
            app_est_num = None

        actual_final = rec.get("final_invoice_inr") or rec.get("verified_amount_inr")
        try:
            actual_final_num = float(actual_final) if actual_final not in (None, "") else None
        except (TypeError, ValueError):
            actual_final_num = None

        rows.append(
            {
                "admission_id_masked": mask_identifier(adm_id, prefix="ADM"),
                "app_status": str(rec.get("status") or ""),
                "app_raw_billing_mode": str(raw_mode or "unknown"),
                "app_billing_mode": _canonical_billing_mode(raw_mode),
                "app_case_complexity": str(adj.get("case_complexity") or ""),
                "app_room_category": str(adj.get("pricing_room_category") or rec.get("ward_room") or ""),
                "app_price_slug": str(adj.get("pricing_price_slug") or rec.get("price_slug") or ""),
                "app_expected_stay_days": adj.get("expected_stay_days") or rec.get("expected_stay_days"),
                "app_estimate_inr": app_est_num,
                "verified_billing_mode": _canonical_billing_mode(rec.get("verified_billing_mode")),
                "verified_amount_inr": actual_final_num,
            }
        )
    return pd.DataFrame(rows)


def compare_live_app_vs_truth(
    live_export_path: Path,
    processed_jsonl_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Match live ECOIN `ai_result` predictions against verified hospital final bills by masked `admission_id`."""
    live_df = load_live_app_export(live_export_path)
    if len(live_df) == 0:
        return {"matched_cases": 0, "message": "No valid admission rows found in live export."}

    if processed_jsonl_path and processed_jsonl_path.exists():
        truth_rows: List[Dict[str, Any]] = []
        for line in processed_jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            adm_m = obj.get("admission_id_masked")
            if not adm_m:
                continue
            f = obj.get("fields") or {}
            truth_rows.append(
                {
                    "admission_id_masked": adm_m,
                    "case_uid": obj.get("case_uid"),
                    "truth_final_invoice_inr": obj.get("verified_amount_inr") or f.get("final_invoice_inr"),
                    "truth_ward_room": f.get("ward_room"),
                    "truth_insurer_name": f.get("insurer_name"),
                    "truth_stay_days": f.get("actual_stay_days") or f.get("expected_stay_days"),
                    "truth_procedure": f.get("proposed_procedure"),
                }
            )
        truth_df = pd.DataFrame(truth_rows).drop_duplicates(subset=["admission_id_masked"])
        merged = live_df.merge(truth_df, on="admission_id_masked", how="inner")
        if len(merged) > 0:
            merged["actual_final_inr"] = merged["verified_amount_inr"].fillna(merged["truth_final_invoice_inr"])
        else:
            merged = live_df.copy()
            merged["actual_final_inr"] = merged["verified_amount_inr"]
    else:
        merged = live_df.copy()
        merged["actual_final_inr"] = merged["verified_amount_inr"]

    valid_amt = merged.dropna(subset=["app_estimate_inr", "actual_final_inr"]).copy()
    valid_amt = valid_amt[(valid_amt["app_estimate_inr"] > 0) & (valid_amt["actual_final_inr"] > 0)]

    est_metrics = (
        evaluate_bill_estimation(valid_amt["actual_final_inr"], valid_amt["app_estimate_inr"])
        if len(valid_amt) > 0
        else {"n_samples": 0}
    )
    err_summary = (
        analyze_estimation_errors(valid_amt, actual_col="actual_final_inr", pred_col="app_estimate_inr")
        if len(valid_amt) > 0
        else {"n_cases": 0, "largest_errors": [], "patterns": [], "suggestions": []}
    )

    cls_sub = merged[
        merged["verified_billing_mode"].isin(["package_billing", "open_billing"])
        & merged["app_billing_mode"].isin(["package_billing", "open_billing"])
    ].copy()
    cls_metrics: Dict[str, Any] = {"n_samples": 0}
    if len(cls_sub) > 0:
        yt = (cls_sub["verified_billing_mode"] == "open_billing").astype(int)
        yp = (cls_sub["app_billing_mode"] == "open_billing").astype(int)
        cls_metrics = evaluate_classification(yt, yp)

    return {
        "live_rows_loaded": int(len(live_df)),
        "matched_cases": int(len(merged)),
        "comparable_amount_cases": int(len(valid_amt)),
        "comparable_billing_mode_cases": int(len(cls_sub)),
        "app_billing_mode_counts": merged["app_raw_billing_mode"].value_counts().to_dict(),
        "estimation_metrics": est_metrics,
        "classification_metrics": cls_metrics,
        "error_summary": err_summary,
        "comparison_rows": merged.to_dict(orient="records"),
    }
