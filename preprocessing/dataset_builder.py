"""Build structured, anonymized, case-level datasets from raw folders and truth JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from extraction.clinical_parser import compute_stay_days, extract_clinical_fields, normalize_room_category
from extraction.pdf_ocr import extract_pdf_pages
from extraction.schemas import ExtractedCaseRecord, ExtractedClinicalFields, OperationLineItem
from utils.privacy import mask_identifier


def _read_json_safe(path: Path) -> Optional[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def _select_case_pdfs(case_dir: Path) -> List[Path]:
    """Prefer split treatment/policy PDFs when available, else non-zero bill/docs PDFs."""
    split_dir = case_dir / "split"
    preferred = [split_dir / "treatment_doc.pdf", split_dir / "policy.pdf"]
    picked = [p for p in preferred if p.exists() and p.stat().st_size > 0]
    if picked:
        return picked
    all_pdfs = sorted(
        p for p in case_dir.rglob("*.pdf")
        if p.stat().st_size > 0 and p.name not in {"aadhar.pdf", "pan.pdf"}
    )
    return all_pdfs


def build_case_record_from_folder(
    case_dir: Path,
    enable_ocr: bool = False,
    max_pages_per_pdf: int = 3,
    ocr_dpi: int = 150,
) -> ExtractedCaseRecord:
    """Extract a masked `ExtractedCaseRecord` from a local case folder."""
    meta = _read_json_safe(case_dir / "meta.json") or {}
    adm_done = _read_json_safe(case_dir / "split" / "admission_done.json") or _read_json_safe(case_dir / "admission_done.json") or {}
    bill_truth = _read_json_safe(case_dir / "split" / "bill_truth.json") or _read_json_safe(case_dir / "bill_truth.json") or {}

    raw_id = meta.get("folder_id") or case_dir.name
    case_uid = mask_identifier(raw_id, prefix="CASE")
    adm_raw = adm_done.get("admission_id")
    adm_masked = mask_identifier(adm_raw, prefix="ADM") if adm_raw is not None else None

    pdfs = _select_case_pdfs(case_dir)
    all_text_parts: List[str] = []
    ocr_pages = 0
    text_pages = 0
    page_confs: List[float] = []

    for pdf_path in pdfs:
        pages = extract_pdf_pages(
            pdf_path,
            ocr_dpi=ocr_dpi,
            max_pages=max_pages_per_pdf,
            enable_ocr=enable_ocr,
            redact_pii=True,
        )
        for pg in pages:
            if pg.text:
                all_text_parts.append(pg.text)
            if pg.method == "pymupdf_text":
                text_pages += 1
            elif pg.method in ("rapidocr", "pytesseract"):
                ocr_pages += 1
            if pg.confidence > 0:
                page_confs.append(pg.confidence)

    combined_text = "\n".join(all_text_parts)
    fields, confs, missing = extract_clinical_fields(combined_text)

    # Overlay verified structured truth fields from `bill_truth.json` (no PII fields copied)
    if bill_truth:
        if bill_truth.get("insurer_name"):
            fields.insurer_name = str(bill_truth["insurer_name"]).strip()
        if bill_truth.get("tpa_name"):
            fields.tpa_name = str(bill_truth["tpa_name"]).strip()
        if bill_truth.get("ward_room"):
            fields.ward_room = normalize_room_category(str(bill_truth["ward_room"]))
        stay = compute_stay_days(bill_truth.get("admission_date"), bill_truth.get("discharge_date"))
        if stay is not None:
            fields.actual_stay_days = stay
            if fields.expected_stay_days is None:
                fields.expected_stay_days = stay
        op_lines: List[OperationLineItem] = []
        for ln in bill_truth.get("operation_lines") or []:
            srv = str(ln.get("service") or "").strip()
            if not srv:
                continue
            op_lines.append(
                OperationLineItem(
                    service=srv,
                    rate=float(ln["rate"]) if ln.get("rate") is not None else None,
                    qty=float(ln["qty"]) if ln.get("qty") is not None else None,
                    price=float(ln["price"]) if ln.get("price") is not None else None,
                )
            )
        fields.operation_lines = op_lines
        if op_lines and not fields.proposed_procedure:
            fields.proposed_procedure = op_lines[0].service
            fields.procedures = [item.service for item in op_lines]
            fields.treatment_plan = fields.treatment_plan or "surgical"

        if bill_truth.get("surgical_subtotal") is not None:
            try:
                fields.surgical_subtotal_inr = float(bill_truth["surgical_subtotal"])
            except (TypeError, ValueError):
                pass
        if bill_truth.get("total_bill_amount") is not None:
            try:
                amt = float(bill_truth["total_bill_amount"])
                if amt > 0:
                    fields.final_invoice_inr = amt
            except (TypeError, ValueError):
                pass
        if bill_truth.get("notes"):
            notes_text = str(bill_truth["notes"])
            _, _, _ = extract_clinical_fields(notes_text)
            if not fields.diagnosis and len(notes_text) > 5:
                fields.diagnosis = notes_text[:160]

    # Recompute missing list after truth overlay
    recomputed_missing: List[str] = []
    if not fields.diagnosis:
        recomputed_missing.append("diagnosis")
    if not fields.proposed_procedure and fields.treatment_plan != "medical_management":
        recomputed_missing.append("proposed_procedure")
    if fields.ward_room == "unknown":
        recomputed_missing.append("ward_room")
    if fields.expected_stay_days is None and fields.actual_stay_days is None:
        recomputed_missing.append("length_of_stay")
    if not fields.insurer_name and not fields.tpa_name:
        recomputed_missing.append("insurer_or_tpa")

    verified_amount = fields.final_invoice_inr
    amount_type = "final_invoice" if verified_amount is not None else "unknown"
    ext_conf = sum(page_confs) / len(page_confs) if page_confs else (0.85 if bill_truth else 0.0)

    return ExtractedCaseRecord(
        case_uid=case_uid,
        admission_id_masked=adm_masked,
        source_files=[mask_identifier(str(p), prefix="FILE") for p in pdfs],
        ocr_pages_count=ocr_pages,
        text_pages_count=text_pages,
        extraction_confidence=round(ext_conf, 4),
        missing_fields=recomputed_missing,
        field_confidences=confs,
        fields=fields,
        verified_billing_mode="unknown",
        billing_mode_source="unlabeled",
        amount_type=amount_type,  # type: ignore[arg-type]
        verified_amount_inr=verified_amount,
    )


def records_to_dataframe(records: Sequence[ExtractedCaseRecord]) -> pd.DataFrame:
    """Flatten `ExtractedCaseRecord` objects into a modeling DataFrame."""
    rows: List[Dict[str, object]] = []
    for rec in records:
        f: ExtractedClinicalFields = rec.fields
        rows.append(
            {
                "case_uid": rec.case_uid,
                "admission_id_masked": rec.admission_id_masked or rec.case_uid,
                "diagnosis": f.diagnosis or "",
                "proposed_procedure": f.proposed_procedure or "",
                "procedures_joined": " | ".join(f.procedures),
                "num_procedures": len(f.procedures),
                "treatment_plan": f.treatment_plan or "unknown",
                "approach": f.approach or "unknown",
                "ward_room": f.ward_room,
                "expected_stay_days": f.expected_stay_days,
                "actual_stay_days": f.actual_stay_days,
                "icu_days": f.icu_days or 0.0,
                "num_comorbidities": len(f.comorbidities),
                "comorbidities_joined": ",".join(f.comorbidities),
                "complication_flag": int(f.complication_flag),
                "redo_surgery_flag": int(f.redo_surgery_flag),
                "emergency_flag": int(f.emergency_flag),
                "insurer_name": f.insurer_name or "",
                "tpa_name": f.tpa_name or "",
                "sum_insured_inr": f.sum_insured_inr,
                "operation_line_count": len(f.operation_lines),
                "surgical_subtotal_inr": f.surgical_subtotal_inr,
                "initial_estimate_inr": f.initial_estimate_inr,
                "preauth_approved_inr": f.preauth_approved_inr,
                "final_invoice_inr": f.final_invoice_inr,
                "verified_billing_mode": rec.verified_billing_mode,
                "billing_mode_source": rec.billing_mode_source,
                "amount_type": rec.amount_type,
                "verified_amount_inr": rec.verified_amount_inr,
                "extraction_confidence": rec.extraction_confidence,
                "missing_field_count": len(rec.missing_fields),
            }
        )
    return pd.DataFrame(rows)


def patient_level_train_val_test_split(
    df: pd.DataFrame,
    group_col: str = "admission_id_masked",
    test_size: float = 0.20,
    val_size: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    """Assign deterministic patient/case-level `split` column (train/val/test) without leakage."""
    out = df.copy()
    if len(out) < 5:
        out["split"] = "train"
        return out

    groups = out[group_col].fillna(out["case_uid"]).astype(str)
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(out, groups=groups))

    out["split"] = "train"
    out.iloc[test_idx, out.columns.get_loc("split")] = "test"

    if len(train_val_idx) >= 5 and val_size > 0:
        rel_val = val_size / max(1e-6, (1.0 - test_size))
        rel_val = min(0.4, max(0.1, rel_val))
        sub_df = out.iloc[train_val_idx]
        sub_groups = groups.iloc[train_val_idx]
        if sub_groups.nunique() >= 3:
            gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=random_state + 1)
            _, val_rel_idx = next(gss_val.split(sub_df, groups=sub_groups))
            val_abs_idx = sub_df.index[val_rel_idx]
            out.loc[val_abs_idx, "split"] = "val"

    return out


def build_dataset_from_local_samples(
    drive_dl_dir: Optional[Path],
    bill_cmp_dir: Optional[Path],
    out_jsonl: Path,
    out_csv: Path,
    extra_case_dirs: Optional[List[Path]] = None,
    enable_ocr: bool = False,
    max_pages_per_pdf: int = 3,
    ocr_dpi: int = 150,
) -> pd.DataFrame:
    """Process local sample directories into anonymized JSONL + CSV with case-level splits."""
    records: List[ExtractedCaseRecord] = []
    seen_folder_names: set[str] = set()

    if drive_dl_dir and drive_dl_dir.exists():
        folders = sorted(p for p in drive_dl_dir.iterdir() if p.is_dir())
        for idx, folder in enumerate(folders, start=1):
            seen_folder_names.add(folder.name)
            records.append(
                build_case_record_from_folder(
                    folder,
                    enable_ocr=enable_ocr,
                    max_pages_per_pdf=max_pages_per_pdf,
                    ocr_dpi=ocr_dpi,
                )
            )
            if idx % 10 == 0 or idx == len(folders):
                print(f"[dataset_builder] Processed {idx}/{len(folders)} primary folders (enable_ocr={enable_ocr})", flush=True)

    for extra_root in extra_case_dirs or []:
        if extra_root.exists():
            for folder in sorted(p for p in extra_root.iterdir() if p.is_dir()):
                if folder.name in seen_folder_names:
                    continue
                seen_folder_names.add(folder.name)
                records.append(
                    build_case_record_from_folder(
                        folder,
                        enable_ocr=enable_ocr,
                        max_pages_per_pdf=max_pages_per_pdf,
                        ocr_dpi=ocr_dpi,
                    )
                )

    if bill_cmp_dir and bill_cmp_dir.exists():
        for bt_path in sorted(bill_cmp_dir.glob("*_bill_truth.json")):
            payload = _read_json_safe(bt_path)
            if not payload:
                continue
            stem = bt_path.name.replace("_bill_truth.json", "")
            pdf_path = bill_cmp_dir / f"{stem}.pdf"
            case_uid = mask_identifier(f"cmp_{stem}", prefix="CASE")
            stay = compute_stay_days(payload.get("admission_date"), payload.get("discharge_date"))
            op_lines = [
                OperationLineItem(
                    service=str(ln.get("service") or "").strip(),
                    rate=float(ln["rate"]) if ln.get("rate") is not None else None,
                    qty=float(ln["qty"]) if ln.get("qty") is not None else None,
                    price=float(ln["price"]) if ln.get("price") is not None else None,
                )
                for ln in (payload.get("operation_lines") or [])
                if str(ln.get("service") or "").strip()
            ]
            amt = float(payload["total_bill_amount"]) if payload.get("total_bill_amount") else None
            fields = ExtractedClinicalFields(
                diagnosis=str(payload.get("notes") or "")[:160] or None,
                proposed_procedure=op_lines[0].service if op_lines else None,
                procedures=[x.service for x in op_lines],
                treatment_plan="surgical" if op_lines else None,
                ward_room=normalize_room_category(payload.get("ward_room")),
                expected_stay_days=stay,
                actual_stay_days=stay,
                insurer_name=str(payload.get("insurer_name") or "").strip() or None,
                tpa_name=str(payload.get("tpa_name") or "").strip() or None,
                surgical_subtotal_inr=float(payload["surgical_subtotal"]) if payload.get("surgical_subtotal") else None,
                final_invoice_inr=amt,
                operation_lines=op_lines,
            )
            records.append(
                ExtractedCaseRecord(
                    case_uid=case_uid,
                    source_files=[mask_identifier(str(pdf_path), prefix="FILE")] if pdf_path.exists() else [],
                    extraction_confidence=0.85,
                    fields=fields,
                    verified_billing_mode="unknown",
                    billing_mode_source="unlabeled",
                    amount_type="final_invoice" if amt else "unknown",
                    verified_amount_inr=amt,
                )
            )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8")

    df = records_to_dataframe(records)
    df = patient_level_train_val_test_split(df)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 2 processed dataset.")
    parser.add_argument("--drive-dl-dir", type=Path, default=None)
    parser.add_argument("--bill-cmp-dir", type=Path, default=None)
    parser.add_argument("--extra-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--out-jsonl", type=Path, default=Path("data/processed/cases.jsonl"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/processed/cases.csv"))
    parser.add_argument("--enable-ocr", action="store_true")
    parser.add_argument("--max-pages", type=int, default=3)
    parser.add_argument("--ocr-dpi", type=int, default=150)
    args = parser.parse_args()

    df = build_dataset_from_local_samples(
        drive_dl_dir=args.drive_dl_dir,
        bill_cmp_dir=args.bill_cmp_dir,
        out_jsonl=args.out_jsonl,
        out_csv=args.out_csv,
        extra_case_dirs=args.extra_dirs,
        enable_ocr=args.enable_ocr,
        max_pages_per_pdf=args.max_pages,
        ocr_dpi=args.ocr_dpi,
    )
    print(f"Built {len(df)} anonymized case records -> {args.out_csv}")


if __name__ == "__main__":
    main()
