"""Normalized hospital pricing master & insurer `.xlsx` tariff workbook loader."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import openpyxl
from pydantic import BaseModel, Field


class TariffItem(BaseModel):
    """Normalized tariff row aligned with ECOIN `hp_master_hospital_price`."""

    price_slug: str
    row_type: str  # ppn_package | grade_fee | hospital_fee | policy_note
    specialty: Optional[str] = None
    ppn_code: Optional[str] = None
    procedure_name: str
    inclusions: Optional[str] = None
    exclusions: Optional[str] = None
    grade_label: Optional[str] = None
    fee_particular: Optional[str] = None
    rate_multi_sharing: float = 0.0
    rate_twin_sharing: float = 0.0
    rate_single_ac: float = 0.0
    rate_deluxe_ac: float = 0.0
    rate_note: Optional[str] = None
    source_file: str = ""

    def rate_for_room(self, room_category: str) -> Optional[float]:
        """Return positive rate for a canonical room category, or None if unavailable."""
        mapping = {
            "multi_sharing": self.rate_multi_sharing,
            "twin_sharing": self.rate_twin_sharing,
            "single_ac": self.rate_single_ac,
            "deluxe_ac": self.rate_deluxe_ac,
        }
        val = mapping.get(room_category, 0.0)
        if val > 0:
            return val
        # Fallback if a single flat rate is stored in multi_sharing (common for ICU/consultation rows)
        if room_category == "icu" and self.rate_multi_sharing > 0:
            return self.rate_multi_sharing
        return None


class TariffCatalog(BaseModel):
    """Collection of normalized tariff items and documented insurer billing rules."""

    items: List[TariffItem] = Field(default_factory=list)
    open_billing_discounts: Dict[str, float] = Field(default_factory=dict)
    source_status: str = "template_incomplete"

    def slugs(self) -> List[str]:
        return sorted({item.price_slug for item in self.items})

    def items_for_slug(self, price_slug: str, row_type: Optional[str] = None) -> List[TariffItem]:
        rows = [i for i in self.items if i.price_slug == price_slug]
        if row_type:
            rows = [i for i in rows if i.row_type == row_type]
        return rows


def _to_float(val: object) -> float:
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val) if val > 0 else 0.0
    cleaned = re.sub(r"[^\d.]", "", str(val))
    if not cleaned:
        return 0.0
    try:
        out = float(cleaned)
        return out if out > 0 else 0.0
    except ValueError:
        return 0.0


def load_csv_tariff_master(csv_path: Path) -> TariffCatalog:
    """Load a CSV tariff master matching `hospital_pricing_master_template.csv`."""
    items: List[TariffItem] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("status", "1")).strip() == "0":
                continue
            items.append(
                TariffItem(
                    price_slug=str(row.get("price_slug") or "standard_price").strip(),
                    row_type=str(row.get("row_type") or "ppn_package").strip(),
                    specialty=str(row.get("specialty") or "").strip() or None,
                    ppn_code=str(row.get("ppn_code") or "").strip() or None,
                    procedure_name=str(row.get("procedure_name") or row.get("fee_particular") or "").strip(),
                    inclusions=str(row.get("inclusions") or "").strip() or None,
                    exclusions=str(row.get("exclusions") or "").strip() or None,
                    grade_label=str(row.get("grade_label") or "").strip() or None,
                    fee_particular=str(row.get("fee_particular") or "").strip() or None,
                    rate_multi_sharing=_to_float(row.get("rate_multi_sharing")),
                    rate_twin_sharing=_to_float(row.get("rate_twin_sharing")),
                    rate_single_ac=_to_float(row.get("rate_single_ac")),
                    rate_deluxe_ac=_to_float(row.get("rate_deluxe_ac")),
                    rate_note=str(row.get("rate_note") or "").strip() or None,
                    source_file=csv_path.name,
                )
            )
    is_template = "template" in csv_path.name.lower()
    return TariffCatalog(
        items=items,
        source_status="template_incomplete" if is_template else "loaded_csv",
    )


def _slug_from_filename(path: Path) -> str:
    stem = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")
    return stem


def _detect_room_cols(header_row: List[str]) -> Dict[str, int]:
    cols: Dict[str, int] = {}
    for idx, cell in enumerate(header_row):
        low = cell.lower().replace("\xa0", " ")
        if any(k in low for k in ("multi", "general", "economy", "g/w", "gw/")):
            cols.setdefault("multi_sharing", idx)
        elif any(k in low for k in ("twin", "semi")):
            cols.setdefault("twin_sharing", idx)
        elif any(k in low for k in ("single", "private", "pvt")) and "non ac" not in low:
            cols.setdefault("single_ac", idx)
        elif any(k in low for k in ("delux", "deluxe")):
            cols.setdefault("deluxe_ac", idx)
    return cols


def parse_xlsx_tariff_workbook(xlsx_path: Path) -> tuple[List[TariffItem], Optional[float]]:
    """Parse an insurer `.xlsx` tariff workbook into normalized `TariffItem` entries."""
    slug = _slug_from_filename(xlsx_path)
    items: List[TariffItem] = []
    open_discount_pct: Optional[float] = None

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
            if not rows:
                continue

            # Scan for open-billing discount notes (e.g., TATA AIG 10% open billing discount)
            for row in rows[:15]:
                joined = " ".join(str(c) for c in row if c is not None)
                if "open billing" in joined.lower():
                    if m := re.search(r"(\d+(?:\.\d+)?)\s*%", joined):
                        open_discount_pct = float(m.group(1))

            # Locate header row containing room columns
            header_idx: Optional[int] = None
            room_cols: Dict[str, int] = {}
            for r_idx, row in enumerate(rows[:20]):
                str_row = [str(c).strip() if c is not None else "" for c in row]
                candidate_cols = _detect_room_cols(str_row)
                if len(candidate_cols) >= 2:
                    header_idx = r_idx
                    room_cols = candidate_cols
                    break

            if header_idx is None:
                continue

            headers = [str(c).strip().lower() if c is not None else "" for c in rows[header_idx]]
            proc_col = next(
                (
                    i
                    for i, h in enumerate(headers)
                    if any(k in h for k in ("procedure", "package", "categorysubname", "particular", "ailment", "surgery grade"))
                ),
                1 if len(headers) > 1 else 0,
            )
            code_col = next((i for i, h in enumerate(headers) if "code" in h), None)
            inc_col = next((i for i, h in enumerate(headers) if "inclusion" in h), None)
            exc_col = next((i for i, h in enumerate(headers) if "exclusion" in h), None)

            is_room_or_grade_sheet = any(
                k in sheet_name.lower() for k in ("room", "grade", "sheet 2", "gradation")
            )
            current_specialty: Optional[str] = None

            for row in rows[header_idx + 1 :]:
                if not any(v is not None and str(v).strip() for v in row):
                    continue
                proc_val = str(row[proc_col]).strip() if proc_col < len(row) and row[proc_col] is not None else ""
                if not proc_val:
                    continue

                rates = {k: _to_float(row[c]) if c < len(row) else 0.0 for k, c in room_cols.items()}
                has_any_rate = any(v > 0 for v in rates.values())
                if not has_any_rate:
                    # Often a specialty section banner row (e.g. CARDIOLOGY, E.N.T)
                    if len(proc_val) <= 60 and proc_val.upper() == proc_val:
                        current_specialty = proc_val.title()
                    continue

                row_type = "ppn_package"
                low_proc = proc_val.lower()
                if is_room_or_grade_sheet:
                    if any(k in low_proc for k in ("room rent", "icu", "iccu", "consultation", "visit", "nursing")):
                        row_type = "hospital_fee"
                    elif any(k in low_proc for k in ("grade", "minor", "intermediate", "major", "supra")):
                        row_type = "grade_fee"
                    else:
                        row_type = "hospital_fee"

                items.append(
                    TariffItem(
                        price_slug=slug,
                        row_type=row_type,
                        specialty=current_specialty,
                        ppn_code=(
                            str(row[code_col]).strip()
                            if code_col is not None and code_col < len(row) and row[code_col] is not None
                            else None
                        ),
                        procedure_name=proc_val,
                        inclusions=(
                            str(row[inc_col]).strip()
                            if inc_col is not None and inc_col < len(row) and row[inc_col] is not None
                            else None
                        ),
                        exclusions=(
                            str(row[exc_col]).strip()
                            if exc_col is not None and exc_col < len(row) and row[exc_col] is not None
                            else None
                        ),
                        grade_label=proc_val if row_type == "grade_fee" else None,
                        fee_particular=proc_val if row_type != "ppn_package" else None,
                        rate_multi_sharing=rates.get("multi_sharing", 0.0),
                        rate_twin_sharing=rates.get("twin_sharing", 0.0),
                        rate_single_ac=rates.get("single_ac", 0.0),
                        rate_deluxe_ac=rates.get("deluxe_ac", 0.0),
                        source_file=xlsx_path.name,
                    )
                )
    finally:
        wb.close()

    return items, open_discount_pct


def load_tariff_directory(tariff_dir: Path, fallback_csv: Optional[Path] = None) -> TariffCatalog:
    """Load all `.xlsx` and `.csv` tariffs in `tariff_dir`, or fallback to CSV template."""
    items: List[TariffItem] = []
    discounts: Dict[str, float] = {}

    if tariff_dir.exists():
        for xlsx_path in sorted(tariff_dir.glob("*.xlsx")):
            parsed_items, disc = parse_xlsx_tariff_workbook(xlsx_path)
            items.extend(parsed_items)
            if disc is not None:
                discounts[_slug_from_filename(xlsx_path)] = disc
        for csv_path in sorted(tariff_dir.glob("*.csv")):
            cat = load_csv_tariff_master(csv_path)
            items.extend(cat.items)

    if items:
        return TariffCatalog(items=items, open_billing_discounts=discounts, source_status="loaded_from_tariffs")

    if fallback_csv and fallback_csv.exists():
        return load_csv_tariff_master(fallback_csv)

    return TariffCatalog(items=[], source_status="missing_tariff_master")


def export_catalog_json(catalog: TariffCatalog, out_path: Path) -> None:
    """Persist normalized tariff catalog as JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(catalog.model_dump(), indent=2), encoding="utf-8")
