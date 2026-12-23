"""Leakage-free feature builder for classification and bill estimation."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from pricing_engine.tariff_loader import TariffCatalog, TariffItem


_INSURER_SLUG_HINTS: List[Tuple[str, str]] = [
    ("bajaj", "bajaj"),
    ("healthindia", "healthindia"),
    ("health india", "healthindia"),
    ("navi", "navi"),
    ("paramount", "paramount_2026"),
    ("tata", "tata_aig"),
    ("star", "star_health"),
    ("oriental", "gipsa"),
    ("new india", "gipsa"),
    ("united india", "gipsa"),
    ("national insurance", "gipsa"),
    ("aditya birla", "aditya_birla"),
    ("icici", "icici"),
    ("sbi", "sbi"),
]


def resolve_price_slug(insurer_name: Optional[str], tpa_name: Optional[str], catalog: Optional[TariffCatalog] = None) -> str:
    """Resolve canonical insurer/TPA price slug without silently inventing prices."""
    combined = f"{insurer_name or ''} {tpa_name or ''}".lower().strip()
    available = set(catalog.slugs()) if catalog else set()
    for kw, slug in _INSURER_SLUG_HINTS:
        if kw in combined:
            if not available or slug in available:
                return slug
            if slug == "paramount_2026" and "paramount" in available:
                return "paramount"
            return slug
    return "standard_price"


def _token_similarity(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return 0.0
    jaccard = len(ta & tb) / len(ta | tb)
    seq = SequenceMatcher(None, a.lower(), b.lower()).ratio()
    return 0.6 * jaccard + 0.4 * seq


def best_tariff_match(
    procedure_text: str,
    price_slug: str,
    catalog: Optional[TariffCatalog],
    row_type: str = "ppn_package",
) -> Tuple[Optional[TariffItem], float]:
    """Find the closest tariff row in `catalog` for `procedure_text`."""
    if not catalog or not procedure_text.strip():
        return None, 0.0
    candidates = catalog.items_for_slug(price_slug, row_type=row_type)
    if not candidates and price_slug != "standard_price":
        # Fallback across all loaded packages if insurer-specific sheet is absent
        candidates = [i for i in catalog.items if i.row_type == row_type]

    best_item: Optional[TariffItem] = None
    best_score = 0.0
    for item in candidates:
        score = _token_similarity(procedure_text, item.procedure_name)
        if score > best_score:
            best_score = score
            best_item = item
    return best_item, round(best_score, 4)


def enrich_leakage_free_features(
    df: pd.DataFrame,
    catalog: Optional[TariffCatalog] = None,
    package_match_threshold: float = 0.45,
) -> pd.DataFrame:
    """Compute strictly pre-billing features (no target amounts or final bill lines)."""
    out = df.copy()
    for col in (
        "diagnosis",
        "proposed_procedure",
        "procedures_joined",
        "treatment_plan",
        "approach",
        "ward_room",
        "insurer_name",
        "tpa_name",
        "comorbidities_joined",
    ):
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str)

    for num_col, default in (
        ("expected_stay_days", np.nan),
        ("actual_stay_days", np.nan),
        ("icu_days", 0.0),
        ("num_procedures", 1),
        ("num_comorbidities", 0),
        ("complication_flag", 0),
        ("redo_surgery_flag", 0),
        ("emergency_flag", 0),
        ("sum_insured_inr", np.nan),
    ):
        if num_col not in out.columns:
            out[num_col] = default
        out[num_col] = pd.to_numeric(out[num_col], errors="coerce")

    out["stay_days_clean"] = (
        out["expected_stay_days"]
        .fillna(out["actual_stay_days"])
        .fillna(2.0)
        .clip(lower=1.0, upper=90.0)
    )
    out["icu_days_clean"] = out["icu_days"].fillna(0.0).clip(lower=0.0, upper=60.0)
    out["num_procedures_clean"] = out["num_procedures"].fillna(1).clip(lower=0, upper=15)
    out["num_comorbidities_clean"] = out["num_comorbidities"].fillna(0).clip(lower=0, upper=10)
    out["is_star_health"] = (
        out["insurer_name"].str.lower().str.contains("star")
        | out["tpa_name"].str.lower().str.contains("star")
    ).astype(int)

    out["clinical_text"] = (
        out["diagnosis"].str.strip()
        + " "
        + out["proposed_procedure"].str.strip()
        + " "
        + out["procedures_joined"].str.strip()
        + " "
        + out["treatment_plan"].str.strip()
        + " "
        + out["approach"].str.strip()
        + " "
        + out["comorbidities_joined"].str.strip()
    ).str.strip()

    slugs: List[str] = []
    match_scores: List[float] = []
    has_pkg_match: List[int] = []
    matched_pkg_rates: List[float] = []

    for _, row in out.iterrows():
        slug = resolve_price_slug(row["insurer_name"], row["tpa_name"], catalog)
        slugs.append(slug)
        proc = row["proposed_procedure"] or row["procedures_joined"] or row["diagnosis"]
        item, score = best_tariff_match(proc, slug, catalog, row_type="ppn_package")
        match_scores.append(score)
        has_pkg_match.append(int(item is not None and score >= package_match_threshold))
        rate = item.rate_for_room(row["ward_room"] or "twin_sharing") if item else None
        if rate is None and item is not None:
            rate = item.rate_twin_sharing or item.rate_multi_sharing or item.rate_single_ac or 0.0
        matched_pkg_rates.append(float(rate or 0.0))

    out["resolved_price_slug"] = slugs
    out["tariff_match_score"] = match_scores
    out["has_tariff_package_match"] = has_pkg_match
    out["matched_tariff_pkg_rate"] = matched_pkg_rates
    return out
