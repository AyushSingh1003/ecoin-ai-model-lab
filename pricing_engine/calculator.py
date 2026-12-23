"""Deterministic hospital pricing calculation engine using approved rate cards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from features.case_features import best_tariff_match, resolve_price_slug
from pricing_engine.tariff_loader import TariffCatalog, TariffItem


class PricedLineItem(BaseModel):
    """Single deterministic charge line item."""

    line_type: str  # ppn_package | grade_fee | room_rent | icu_charge | consultation | discount | tax
    description: str
    tariff_code: Optional[str] = None
    unit_rate_inr: float
    quantity: float
    rule_multiplier: float = 1.0
    amount_inr: float
    source_file: str = ""


class PricingCalculationResult(BaseModel):
    """Complete itemized deterministic calculation with missing-price warnings."""

    price_slug: str
    billing_mode: Literal["package_billing", "open_billing"]
    room_category: str
    pricing_status: Literal["complete", "incomplete", "template_incomplete"]
    lines: List[PricedLineItem] = Field(default_factory=list)
    subtotal_inr: float = 0.0
    discount_inr: float = 0.0
    tax_inr: float = 0.0
    total_inr: float = 0.0
    missing_prices: List[str] = Field(default_factory=list)
    explanations: List[str] = Field(default_factory=list)


def load_billing_rules(rules_path: Optional[Path] = None) -> Dict[str, object]:
    """Load documented billing rules JSON, returning safe defaults if missing."""
    if rules_path and rules_path.exists():
        return json.loads(rules_path.read_text(encoding="utf-8"))
    return {
        "status": "template_incomplete",
        "multiple_procedure_percentages": [100, 50, 25],
        "default_discount_pct": 0.0,
        "tax_rules": {"gst_exempt_healthcare": True, "consumable_tax_pct": 0.0},
    }


def _find_hospital_fee(items: List[TariffItem], keywords: tuple[str, ...]) -> Optional[TariffItem]:
    for item in items:
        low = f"{item.procedure_name} {item.fee_particular or ''}".lower()
        if any(kw in low for kw in keywords):
            return item
    return None


def calculate_deterministic_bill(
    catalog: TariffCatalog,
    procedures: List[str],
    room_category: str = "twin_sharing",
    stay_days: float = 2.0,
    icu_days: float = 0.0,
    insurer_name: Optional[str] = None,
    tpa_name: Optional[str] = None,
    billing_mode: Literal["package_billing", "open_billing"] = "package_billing",
    rules: Optional[Dict[str, object]] = None,
) -> PricingCalculationResult:
    """Calculate an itemized estimate strictly from `catalog` without inventing prices."""
    rules_cfg = rules or load_billing_rules()
    slug = resolve_price_slug(insurer_name, tpa_name, catalog)
    slug_items = catalog.items_for_slug(slug)
    if not slug_items and slug != "standard_price":
        slug_items = catalog.items_for_slug("standard_price")

    multi_pcts = list(rules_cfg.get("multiple_procedure_percentages", [100, 50, 25]))  # type: ignore[arg-type]
    lines: List[PricedLineItem] = []
    missing_prices: List[str] = []
    explanations: List[str] = [f"Resolved tariff slug: `{slug}` (catalog status: `{catalog.source_status}`)."]

    clean_procs = [p.strip() for p in procedures if p and p.strip()]
    if not clean_procs:
        missing_prices.append("No procedures specified for pricing calculation")

    # 1. Procedure pricing (package or grade)
    if billing_mode == "package_billing":
        for idx, proc in enumerate(clean_procs):
            match_item, score = best_tariff_match(proc, slug, catalog, row_type="ppn_package")
            if match_item is None or score < 0.40:
                missing_prices.append(f"Package rate unavailable for procedure: '{proc}'")
                explanations.append(f"Procedure '{proc}' did not match any PPN package (best score={score:.2f}).")
                continue
            rate = match_item.rate_for_room(room_category)
            if rate is None:
                missing_prices.append(f"Room '{room_category}' rate missing for package '{match_item.procedure_name}'")
                continue
            pct = float(multi_pcts[idx]) if idx < len(multi_pcts) else float(multi_pcts[-1])
            mult = pct / 100.0
            amt = round(rate * mult, 2)
            lines.append(
                PricedLineItem(
                    line_type="ppn_package",
                    description=f"{match_item.procedure_name} ({int(pct)}%)",
                    tariff_code=match_item.ppn_code,
                    unit_rate_inr=rate,
                    quantity=1.0,
                    rule_multiplier=mult,
                    amount_inr=amt,
                    source_file=match_item.source_file,
                )
            )
            explanations.append(
                f"Matched PPN package '{match_item.procedure_name}' (score={score:.2f}) at {room_category} rate INR {rate:,.0f} x {int(pct)}%."
            )
    else:
        for idx, proc in enumerate(clean_procs):
            match_item, score = best_tariff_match(proc, slug, catalog, row_type="grade_fee")
            if match_item is None or score < 0.25:
                missing_prices.append(f"Surgical grade tariff missing for open-bill procedure: '{proc}'")
                continue
            rate = match_item.rate_for_room(room_category)
            if rate is None:
                missing_prices.append(f"Room '{room_category}' rate missing for grade '{match_item.procedure_name}'")
                continue
            pct = float(multi_pcts[idx]) if idx < len(multi_pcts) else float(multi_pcts[-1])
            mult = pct / 100.0
            amt = round(rate * mult, 2)
            lines.append(
                PricedLineItem(
                    line_type="grade_fee",
                    description=f"{match_item.procedure_name} ({int(pct)}%)",
                    tariff_code=match_item.ppn_code,
                    unit_rate_inr=rate,
                    quantity=1.0,
                    rule_multiplier=mult,
                    amount_inr=amt,
                    source_file=match_item.source_file,
                )
            )
            explanations.append(
                f"Applied grade tariff '{match_item.procedure_name}' at {room_category} rate INR {rate:,.0f} x {int(pct)}%."
            )

        # Open billing adds ward stay, doctor consultation, and ICU charges from hospital_fee rows
        fee_rows = [i for i in slug_items if i.row_type == "hospital_fee"]
        ward_days = max(0.0, float(stay_days) - float(icu_days))
        if ward_days > 0:
            room_row = _find_hospital_fee(fee_rows, ("room rent",))
            room_rate = room_row.rate_for_room(room_category) if room_row else None
            if room_rate is not None:
                lines.append(
                    PricedLineItem(
                        line_type="room_rent",
                        description=f"Room Rent ({room_category})",
                        unit_rate_inr=room_rate,
                        quantity=ward_days,
                        amount_inr=round(room_rate * ward_days, 2),
                        source_file=room_row.source_file if room_row else "",
                    )
                )
                explanations.append(f"Added {ward_days:g} ward days x INR {room_rate:,.0f}/day.")
            else:
                missing_prices.append(f"Room rent rate unavailable for '{room_category}' under '{slug}'")

            doc_row = _find_hospital_fee(fee_rows, ("specialist consultation", "doctor consultation", "doctor visit"))
            doc_rate = doc_row.rate_for_room(room_category) if doc_row else None
            if doc_rate is not None:
                lines.append(
                    PricedLineItem(
                        line_type="consultation",
                        description="Specialist Consultation",
                        unit_rate_inr=doc_rate,
                        quantity=ward_days,
                        amount_inr=round(doc_rate * ward_days, 2),
                        source_file=doc_row.source_file if doc_row else "",
                    )
                )
        if icu_days > 0:
            icu_row = _find_hospital_fee(fee_rows, ("icu", "iccu"))
            icu_rate = icu_row.rate_for_room("icu") if icu_row else None
            if icu_rate is not None:
                lines.append(
                    PricedLineItem(
                        line_type="icu_charge",
                        description="ICU Charges",
                        unit_rate_inr=icu_rate,
                        quantity=icu_days,
                        amount_inr=round(icu_rate * icu_days, 2),
                        source_file=icu_row.source_file if icu_row else "",
                    )
                )
                explanations.append(f"Added {icu_days:g} ICU days x INR {icu_rate:,.0f}/day.")
            else:
                missing_prices.append(f"ICU daily rate unavailable under '{slug}'")

    subtotal = round(sum(ln.amount_inr for ln in lines), 2)

    # Documented insurer open-billing discount (e.g., TATA AIG 10%)
    discount_pct = float(catalog.open_billing_discounts.get(slug, 0.0)) if billing_mode == "open_billing" else 0.0
    if discount_pct == 0.0:
        discount_pct = float(rules_cfg.get("default_discount_pct", 0.0))
    discount_inr = round(subtotal * (discount_pct / 100.0), 2) if discount_pct > 0 else 0.0
    if discount_inr > 0:
        explanations.append(f"Applied documented {discount_pct:.1f}% discount (-INR {discount_inr:,.2f}).")

    tax_cfg = rules_cfg.get("tax_rules", {}) if isinstance(rules_cfg.get("tax_rules"), dict) else {}
    tax_pct = 0.0 if tax_cfg.get("gst_exempt_healthcare", True) else float(tax_cfg.get("consumable_tax_pct", 0.0))
    tax_inr = round((subtotal - discount_inr) * (tax_pct / 100.0), 2) if tax_pct > 0 else 0.0
    total_inr = round(max(0.0, subtotal - discount_inr + tax_inr), 2)

    if catalog.source_status == "template_incomplete":
        status: Literal["complete", "incomplete", "template_incomplete"] = "template_incomplete"
    elif missing_prices:
        status = "incomplete"
    else:
        status = "complete"

    return PricingCalculationResult(
        price_slug=slug,
        billing_mode=billing_mode,
        room_category=room_category,
        pricing_status=status,
        lines=lines,
        subtotal_inr=subtotal,
        discount_inr=discount_inr,
        tax_inr=tax_inr,
        total_inr=total_inr,
        missing_prices=missing_prices,
        explanations=explanations,
    )
