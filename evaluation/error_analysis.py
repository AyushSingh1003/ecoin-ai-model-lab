"""Error analysis and pattern discovery for classification and bill estimation."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def analyze_classification_errors(df: pd.DataFrame, y_true_col: str, y_pred_col: str) -> Dict[str, Any]:
    """Identify misclassified cases and recurring error patterns."""
    if len(df) == 0 or y_true_col not in df.columns or y_pred_col not in df.columns:
        return {"misclassified_count": 0, "patterns": [], "cases": []}

    err_df = df[df[y_true_col].astype(str) != df[y_pred_col].astype(str)].copy()
    patterns: List[str] = []
    if len(err_df) > 0:
        if "insurer_name" in err_df.columns:
            top_ins = err_df["insurer_name"].fillna("MISSING").value_counts().head(3).to_dict()
            patterns.append(f"Top insurers in misclassified cases: {top_ins}")
        if "missing_field_count" in err_df.columns:
            avg_miss_err = float(err_df["missing_field_count"].mean())
            avg_miss_ok = float(df.loc[df.index.difference(err_df.index), "missing_field_count"].mean()) if len(df) > len(err_df) else 0.0
            patterns.append(
                f"Mean missing fields on errors ({avg_miss_err:.2f}) vs correct ({avg_miss_ok:.2f})"
            )

    cols = [c for c in ("case_uid", "insurer_name", "ward_room", "proposed_procedure", y_true_col, y_pred_col) if c in err_df.columns]
    return {
        "misclassified_count": int(len(err_df)),
        "patterns": patterns,
        "cases": err_df[cols].head(50).to_dict(orient="records"),
    }


def analyze_estimation_errors(
    df: pd.DataFrame,
    actual_col: str = "verified_amount_inr",
    pred_col: str = "predicted_amount_inr",
    top_n: int = 20,
) -> Dict[str, Any]:
    """Find largest estimation errors, segment breakdown, and improvement suggestions."""
    valid = df.copy()
    valid[actual_col] = pd.to_numeric(valid[actual_col], errors="coerce")
    valid[pred_col] = pd.to_numeric(valid[pred_col], errors="coerce")
    valid = valid.dropna(subset=[actual_col, pred_col])
    valid = valid[valid[actual_col] > 0].copy()

    if len(valid) == 0:
        return {"n_cases": 0, "largest_errors": [], "patterns": [], "suggestions": []}

    valid["signed_error_inr"] = (valid[pred_col] - valid[actual_col]).round(2)
    valid["abs_error_inr"] = valid["signed_error_inr"].abs().round(2)
    valid["ape_pct"] = ((valid["abs_error_inr"] / valid[actual_col]) * 100.0).round(2)

    largest = valid.sort_values("abs_error_inr", ascending=False).head(top_n)
    patterns: List[str] = []
    suggestions: List[str] = []

    over_cnt = int((valid["signed_error_inr"] > 0).sum())
    under_cnt = int((valid["signed_error_inr"] < 0).sum())
    patterns.append(f"Overestimated {over_cnt}/{len(valid)} cases; underestimated {under_cnt}/{len(valid)} cases.")

    if "ward_room" in valid.columns:
        by_room = valid.groupby("ward_room")["abs_error_inr"].agg(["count", "mean"]).round(2)
        worst_room = by_room.sort_values("mean", ascending=False).head(2).to_dict(orient="index")
        patterns.append(f"Highest MAE by room category: {worst_room}")

    if "missing_field_count" in valid.columns and (valid["missing_field_count"] >= 2).any():
        hi_miss_mae = float(valid.loc[valid["missing_field_count"] >= 2, "abs_error_inr"].mean())
        lo_miss_mae = float(valid.loc[valid["missing_field_count"] < 2, "abs_error_inr"].mean()) if (valid["missing_field_count"] < 2).any() else hi_miss_mae
        patterns.append(
            f"MAE with >=2 missing fields: INR {hi_miss_mae:,.0f} vs <2 missing fields: INR {lo_miss_mae:,.0f}"
        )
        if hi_miss_mae > lo_miss_mae * 1.15:
            suggestions.append("Run local OCR on scanned treatment PDFs to populate diagnosis/LOS/procedure fields.")

    if "tariff_match_score" in valid.columns and (valid["tariff_match_score"] < 0.45).any():
        suggestions.append("Import complete hospital PPN/grade master (including GIPSA/Star PDFs) to raise deterministic coverage.")
    suggestions.append("Capture verified package vs open-billing labels and separate preauth vs final invoice amounts in live exports.")

    show_cols = [
        c
        for c in (
            "case_uid",
            "insurer_name",
            "ward_room",
            "proposed_procedure",
            "stay_days_clean",
            actual_col,
            pred_col,
            "signed_error_inr",
            "abs_error_inr",
            "ape_pct",
        )
        if c in largest.columns
    ]

    return {
        "n_cases": int(len(valid)),
        "largest_errors": largest[show_cols].to_dict(orient="records"),
        "patterns": patterns,
        "suggestions": suggestions,
    }
