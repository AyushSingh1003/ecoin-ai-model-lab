"""Excel and management summary report exporters."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def export_evaluation_excel(
    out_path: Path,
    case_results_df: pd.DataFrame,
    classification_metrics: Dict[str, Dict[str, Any]],
    estimation_metrics: Dict[str, Dict[str, Any]],
    error_summary: Dict[str, Any],
) -> Path:
    """Export multi-sheet patient-level (masked) evaluation workbook to Excel."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        # Sheet 1: Patient/case-level comparison (masked IDs only)
        safe_cols = [c for c in case_results_df.columns if c not in {"patient_name", "mobile_no", "aadhar_no", "pan_no"}]
        case_results_df[safe_cols].to_excel(writer, sheet_name="Case_Level_Comparison", index=False)

        # Sheet 2: Estimation model metrics
        est_rows: List[Dict[str, Any]] = []
        for model_name, metrics in estimation_metrics.items():
            est_rows.append({"model": model_name, **metrics})
        pd.DataFrame(est_rows).to_excel(writer, sheet_name="Estimation_Metrics", index=False)

        # Sheet 3: Classification model metrics
        cls_rows: List[Dict[str, Any]] = []
        for model_name, metrics in classification_metrics.items():
            flat = {k: v for k, v in metrics.items() if k not in ("confusion_matrix", "per_class")}
            cls_rows.append({"model": model_name, **flat})
        pd.DataFrame(cls_rows).to_excel(writer, sheet_name="Classification_Metrics", index=False)

        # Sheet 4: Largest errors & patterns
        largest = error_summary.get("largest_errors") or []
        pd.DataFrame(largest).to_excel(writer, sheet_name="Largest_Bill_Errors", index=False)

    return out_path


def write_management_summary(
    out_path: Path,
    dataset_info: Dict[str, Any],
    classification_metrics: Dict[str, Dict[str, Any]],
    estimation_metrics: Dict[str, Dict[str, Any]],
    error_summary: Dict[str, Any],
) -> Path:
    """Write a concise management summary Markdown report."""
    lines = [
        "# ECOIN AI Model Lab — Evaluation & Management Summary",
        "",
        "## 1. Dataset & Split Integrity",
        "",
    ]
    for k, v in dataset_info.items():
        lines.append(f"- **{k}:** {v}")

    lines.extend(["", "## 2. Bill Estimation Results (Final Invoice — Held-out Test Set)", ""])
    if estimation_metrics:
        lines.append("| Model | N | MAE (INR) | RMSE (INR) | MAPE (%) | MdAPE (%) | <=10% | <=20% | Mean Bias (INR) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mname, m in estimation_metrics.items():
            lines.append(
                f"| {mname} | {m.get('n_samples', 0)} | {m.get('mae_inr', '-')} | {m.get('rmse_inr', '-')} | "
                f"{m.get('mape_pct', '-')} | {m.get('median_ape_pct', '-')} | "
                f"{m.get('within_10pct', '-')}% | {m.get('within_20pct', '-')}% | {m.get('mean_bias_inr', '-')} |"
            )
    else:
        lines.append("- No bill estimation models evaluated yet.")

    lines.extend(["", "## 3. Package vs Open Bill Classification Results", ""])
    if classification_metrics:
        lines.append("| Model | Label Source | N | Accuracy | Precision | Recall | F1 | ECE |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for mname, m in classification_metrics.items():
            lines.append(
                f"| {mname} | {m.get('label_source', 'unspecified')} | {m.get('n_samples', 0)} | "
                f"{m.get('accuracy', '-')} | {m.get('precision_macro', '-')} | "
                f"{m.get('recall_macro', '-')} | {m.get('f1_macro', '-')} | {m.get('ece', '-')} |"
            )
    else:
        lines.append("- Verified `package_billing` vs `open_billing` labels are not yet present in the dataset.")

    lines.extend(["", "## 4. Key Error Patterns & Recommendations", ""])
    for pat in error_summary.get("patterns") or []:
        lines.append(f"- {pat}")
    for sug in error_summary.get("suggestions") or []:
        lines.append(f"- **Recommendation:** {sug}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
