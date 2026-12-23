"""Phase 1 Dataset & PDF Data-Quality Inspector.

Inspects a raw historical folder and optional external evaluation CSV/JSON
without leaking PII or modifying source files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from utils.privacy import mask_identifier

try:
    import pymupdf as fitz  # PyMuPDF

    HAS_PYMUPDF = True
except ImportError:  # pragma: no cover - environment dependent
    HAS_PYMUPDF = False

try:
    import pdfplumber

    HAS_PDFPLUMBER = True
except ImportError:  # pragma: no cover - environment dependent
    HAS_PDFPLUMBER = False


@dataclass
class PdfCheckResult:
    """Inspection result for a single PDF file (never stores PII text)."""

    masked_file_id: str
    size_bytes: int
    sha256: Optional[str]
    valid_pdf_header: bool
    inspection_mode: str
    page_count: Optional[int]
    selectable_text_pages: Optional[int]
    scanned_image_pages: Optional[int]
    needs_ocr: Optional[bool]
    error: Optional[str] = None


@dataclass
class DataQualitySummary:
    """Aggregate Phase 1 data-quality report metrics."""

    input_dir: str
    total_case_folders: int = 0
    total_pdf_files: int = 0
    zero_byte_pdfs: int = 0
    invalid_header_pdfs: int = 0
    readable_pdfs: int = 0
    selectable_text_pdfs: int = 0
    ocr_required_pdfs: int = 0
    mixed_or_unknown_pdfs: int = 0
    duplicate_pdf_groups: int = 0
    duplicate_extra_pdf_files: int = 0
    total_png_files: int = 0
    meta_json_count: int = 0
    classification_json_count: int = 0
    admission_done_json_count: int = 0
    bill_truth_json_count: int = 0
    zero_byte_json_count: int = 0
    corrupt_json_count: int = 0
    valid_bill_amount_count: int = 0
    missing_or_zero_bill_amount_count: int = 0
    bill_amount_min: Optional[float] = None
    bill_amount_median: Optional[float] = None
    bill_amount_max: Optional[float] = None
    explicit_billing_mode_labels: int = 0
    amount_type_counts: Dict[str, int] = field(default_factory=dict)
    page_category_counts: Dict[str, int] = field(default_factory=dict)
    external_eval_cases: int = 0
    verified_id_overlap_count: int = 0
    issues: List[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hash of a file in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_pdf_file(path: Path, min_chars_per_page: int = 40) -> PdfCheckResult:
    """Inspect a PDF for size, header integrity, and selectable text vs OCR need."""
    masked_id = mask_identifier(str(path), prefix="PDF")
    size = path.stat().st_size
    if size == 0:
        return PdfCheckResult(
            masked_file_id=masked_id,
            size_bytes=0,
            sha256=None,
            valid_pdf_header=False,
            inspection_mode="size_check",
            page_count=0,
            selectable_text_pages=0,
            scanned_image_pages=0,
            needs_ocr=None,
            error="zero_byte_file",
        )

    raw_head = path.open("rb").read(16)
    valid_header = raw_head.startswith(b"%PDF-")
    file_hash = sha256_file(path)

    if not valid_header:
        return PdfCheckResult(
            masked_file_id=masked_id,
            size_bytes=size,
            sha256=file_hash,
            valid_pdf_header=False,
            inspection_mode="header_check",
            page_count=None,
            selectable_text_pages=None,
            scanned_image_pages=None,
            needs_ocr=None,
            error="invalid_pdf_header",
        )

    if HAS_PYMUPDF:
        try:
            with fitz.open(path) as doc:
                page_count = len(doc)
                text_pages = 0
                scanned_pages = 0
                for page in doc:
                    txt = page.get_text("text").strip()
                    if len(txt) >= min_chars_per_page:
                        text_pages += 1
                    else:
                        scanned_pages += 1
                needs_ocr = scanned_pages > 0
                return PdfCheckResult(
                    masked_file_id=masked_id,
                    size_bytes=size,
                    sha256=file_hash,
                    valid_pdf_header=True,
                    inspection_mode="pymupdf",
                    page_count=page_count,
                    selectable_text_pages=text_pages,
                    scanned_image_pages=scanned_pages,
                    needs_ocr=needs_ocr,
                )
        except Exception as exc:  # pragma: no cover - corrupt PDF edge
            return PdfCheckResult(
                masked_file_id=masked_id,
                size_bytes=size,
                sha256=file_hash,
                valid_pdf_header=True,
                inspection_mode="pymupdf",
                page_count=None,
                selectable_text_pages=None,
                scanned_image_pages=None,
                needs_ocr=None,
                error=f"pymupdf_error: {type(exc).__name__}",
            )

    if HAS_PDFPLUMBER:
        try:
            with pdfplumber.open(path) as pdf:
                page_count = len(pdf.pages)
                text_pages = 0
                scanned_pages = 0
                for page in pdf.pages:
                    txt = (page.extract_text() or "").strip()
                    if len(txt) >= min_chars_per_page:
                        text_pages += 1
                    else:
                        scanned_pages += 1
                return PdfCheckResult(
                    masked_file_id=masked_id,
                    size_bytes=size,
                    sha256=file_hash,
                    valid_pdf_header=True,
                    inspection_mode="pdfplumber",
                    page_count=page_count,
                    selectable_text_pages=text_pages,
                    scanned_image_pages=scanned_pages,
                    needs_ocr=scanned_pages > 0,
                )
        except Exception as exc:  # pragma: no cover
            return PdfCheckResult(
                masked_file_id=masked_id,
                size_bytes=size,
                sha256=file_hash,
                valid_pdf_header=True,
                inspection_mode="pdfplumber",
                page_count=None,
                selectable_text_pages=None,
                scanned_image_pages=None,
                needs_ocr=None,
                error=f"pdfplumber_error: {type(exc).__name__}",
            )

    # Heuristic binary scan fallback when neither PyMuPDF nor pdfplumber is installed
    sample = path.open("rb").read(524288)
    has_font_marker = b"/Font" in sample
    return PdfCheckResult(
        masked_file_id=masked_id,
        size_bytes=size,
        sha256=file_hash,
        valid_pdf_header=True,
        inspection_mode="binary_font_heuristic",
        page_count=None,
        selectable_text_pages=None,
        scanned_image_pages=None,
        needs_ocr=not has_font_marker,
    )


def load_external_verified_ids(external_eval_path: Optional[Path]) -> Tuple[int, Set[str]]:
    """Load verified case/admission/patient IDs (never names) from external eval CSV."""
    if not external_eval_path or not external_eval_path.exists():
        return 0, set()

    ids: Set[str] = set()
    row_count = 0
    if external_eval_path.suffix.lower() == ".csv":
        with external_eval_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                row_count += 1
                for key in ("admission_id", "case_id", "folder_id", "uhid", "ip_number"):
                    val = str(row.get(key) or "").strip()
                    if val:
                        ids.add(f"{key}:{val}")
    return row_count, ids


def inspect_dataset(
    input_dir: Path,
    external_eval_path: Optional[Path] = None,
    min_chars_per_page: int = 40,
) -> DataQualitySummary:
    """Run full Phase 1 inspection on a dataset directory."""
    summary = DataQualitySummary(input_dir=str(input_dir))
    if not input_dir.exists():
        summary.issues.append(f"Input directory does not exist: {input_dir}")
        return summary

    subdirs = [p for p in input_dir.iterdir() if p.is_dir()]
    summary.total_case_folders = len(subdirs)

    pdf_files = sorted(input_dir.rglob("*.pdf"))
    png_files = sorted(input_dir.rglob("*.png"))
    summary.total_pdf_files = len(pdf_files)
    summary.total_png_files = len(png_files)

    hash_counts: Counter[str] = Counter()
    for pdf_path in pdf_files:
        res = inspect_pdf_file(pdf_path, min_chars_per_page=min_chars_per_page)
        if res.size_bytes == 0:
            summary.zero_byte_pdfs += 1
            continue
        if not res.valid_pdf_header:
            summary.invalid_header_pdfs += 1
            continue
        if res.error:
            summary.mixed_or_unknown_pdfs += 1
            continue
        summary.readable_pdfs += 1
        if res.sha256:
            hash_counts[res.sha256] += 1
        if res.needs_ocr is True:
            summary.ocr_required_pdfs += 1
        elif res.needs_ocr is False:
            summary.selectable_text_pdfs += 1
        else:
            summary.mixed_or_unknown_pdfs += 1

    dup_groups = [cnt for cnt in hash_counts.values() if cnt > 1]
    summary.duplicate_pdf_groups = len(dup_groups)
    summary.duplicate_extra_pdf_files = sum(cnt - 1 for cnt in dup_groups)

    historical_ids: Set[str] = set()
    bill_amounts: List[float] = []
    amount_types: Counter[str] = Counter()
    page_categories: Counter[str] = Counter()

    for json_path in sorted(input_dir.rglob("*.json")):
        name = json_path.name
        if json_path.stat().st_size == 0:
            summary.zero_byte_json_count += 1
            continue
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8-sig"))
        except Exception:
            summary.corrupt_json_count += 1
            summary.issues.append(f"Corrupt JSON file: {mask_identifier(str(json_path), 'JSON')}")
            continue

        if name == "meta.json":
            summary.meta_json_count += 1
            folder_id = str(payload.get("folder_id") or "").strip()
            if folder_id:
                historical_ids.add(f"folder_id:{folder_id}")
        elif name == "classification.json":
            summary.classification_json_count += 1
            for page in payload.get("pages") or []:
                cat = str(page.get("category") or "unknown")
                page_categories[cat] += 1
        elif name == "admission_done.json":
            summary.admission_done_json_count += 1
            adm_id = str(payload.get("admission_id") or "").strip()
            if adm_id:
                historical_ids.add(f"admission_id:{adm_id}")
        elif name == "bill_truth.json" or name.endswith("_bill_truth.json"):
            summary.bill_truth_json_count += 1
            amt = payload.get("total_bill_amount")
            try:
                numeric_amt = float(amt) if amt is not None and str(amt).strip() != "" else 0.0
            except (TypeError, ValueError):
                numeric_amt = 0.0
            if numeric_amt > 0:
                summary.valid_bill_amount_count += 1
                bill_amounts.append(numeric_amt)
            else:
                summary.missing_or_zero_bill_amount_count += 1

            raw_type = str(payload.get("amount_type") or "unspecified_bill_truth").strip()
            amount_types[raw_type] += 1

            billing_mode = str(payload.get("billing_mode") or payload.get("verified_billing_mode") or "").strip()
            if billing_mode:
                summary.explicit_billing_mode_labels += 1

    if bill_amounts:
        summary.bill_amount_min = min(bill_amounts)
        summary.bill_amount_median = statistics.median(bill_amounts)
        summary.bill_amount_max = max(bill_amounts)

    summary.amount_type_counts = dict(amount_types)
    summary.page_category_counts = dict(page_categories)

    ext_rows, ext_ids = load_external_verified_ids(external_eval_path)
    summary.external_eval_cases = ext_rows
    summary.verified_id_overlap_count = len(historical_ids.intersection(ext_ids))

    if summary.zero_byte_pdfs > 0:
        summary.issues.append(f"Found {summary.zero_byte_pdfs} zero-byte PDF files requiring re-download or exclusion.")
    if summary.zero_byte_json_count > 0:
        summary.issues.append(f"Found {summary.zero_byte_json_count} zero-byte JSON files requiring exclusion.")
    if summary.bill_truth_json_count > 0 and summary.explicit_billing_mode_labels == 0:
        summary.issues.append(
            "Bill truth JSON files do not contain explicit package vs open_billing labels; "
            "label alignment from verified ECOIN admission records or rate-card reconciliation is required."
        )
    if summary.external_eval_cases == 0:
        summary.issues.append("External 115-case evaluation dataset not yet loaded; overlap check pending.")

    return summary


def format_markdown_report(summary: DataQualitySummary) -> str:
    """Format a Phase 1 data-quality summary as Markdown."""
    lines = [
        "# Phase 1 Data-Quality Report",
        "",
        f"- **Inspected directory:** `{summary.input_dir}`",
        f"- **Case folders found:** {summary.total_case_folders}",
        f"- **Total PDFs:** {summary.total_pdf_files} "
        f"(Readable: {summary.readable_pdfs}, Zero-byte: {summary.zero_byte_pdfs}, Invalid header: {summary.invalid_header_pdfs})",
        f"- **PDF Text vs OCR:** Selectable-text: {summary.selectable_text_pdfs}, "
        f"OCR-required/scanned: {summary.ocr_required_pdfs}, Unknown/error: {summary.mixed_or_unknown_pdfs}",
        f"- **Duplicate PDF hash groups:** {summary.duplicate_pdf_groups} "
        f"(Extra duplicate files: {summary.duplicate_extra_pdf_files})",
        f"- **PNG files:** {summary.total_png_files}",
        f"- **Metadata / Truth JSONs:** meta={summary.meta_json_count}, "
        f"classification={summary.classification_json_count}, "
        f"admission_done={summary.admission_done_json_count}, "
        f"bill_truth={summary.bill_truth_json_count}",
        f"- **Valid positive bill amounts:** {summary.valid_bill_amount_count} "
        f"(Missing/zero: {summary.missing_or_zero_bill_amount_count})",
        f"- **Explicit billing-mode labels (`package` vs `open`):** {summary.explicit_billing_mode_labels}",
        f"- **External evaluation cases checked:** {summary.external_eval_cases} "
        f"(Verified ID overlap: {summary.verified_id_overlap_count})",
        "",
        "## Identified Issues & Gaps",
        "",
    ]
    if summary.issues:
        lines.extend(f"- {issue}" for issue in summary.issues)
    else:
        lines.append("- None detected.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect ECOIN dataset quality (Phase 1).")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with raw historical PDFs/JSONs.")
    parser.add_argument("--external-eval", type=Path, default=None, help="Optional CSV export of live evaluation cases.")
    parser.add_argument("--report-out", type=Path, default=Path("reports/phase1_data_quality_report.md"))
    parser.add_argument("--json-out", type=Path, default=Path("reports/phase1_data_quality_report.json"))
    args = parser.parse_args()

    summary = inspect_dataset(args.input_dir, external_eval_path=args.external_eval)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(format_markdown_report(summary), encoding="utf-8")
    args.json_out.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    print(f"Wrote Phase 1 report to {args.report_out} and {args.json_out}")


if __name__ == "__main__":
    main()
