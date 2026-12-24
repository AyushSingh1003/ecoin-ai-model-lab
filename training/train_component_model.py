"""Train real INR component models & empirical lookup tables per hospital_id x case_type.

Case types:
  - medical_ward     : non-surgical, no ICU
  - medical_icu      : non-surgical with ICU days > 0 (or critical sepsis/pancreatitis/shock)
  - ortho_trauma     : fracture / fixation / implant / arthroplasty surgery outside PPN
  - surgical_open    : itemized open non-trauma surgery (Surgeon/OT/Anesthesia separate)
  - grade_fee_minor  : grade-based surgery, stay <= 2 days
  - grade_fee_major  : grade-based surgery, stay >= 3 days
  - ppn_package      : standard PPN package (deterministic tariff — ML never overrides!)

Outputs:
  - models/artifacts/cost_component_stats.json   (empirical p25/median/mean/p75 per hospital_id x case_type)
  - models/artifacts/ancillary_per_day_quantiles.joblib (p25 / p50 / p75 XGB regressors for non-PPN)
  - data/processed/component_cost_cases.csv
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LAB_ROOT = Path(r"c:\Users\Admin\Documents\GitHub\ecoin-ai-model-lab")
sys.path.insert(0, str(LAB_ROOT))

from training.train_structured_models import (
    _best_ppn_similarity,
    _classify_bill_ops,
    _infer_approach,
    _is_holdout_patient,
    _load_ppn_catalog_by_slug,
    _norm_patient,
    _resolve_tpa_slug,
)
from utils.privacy import mask_identifier, redact_text_pii

PAIRED_FILES = [
    (Path(r"D:\ecoin-stack\tmp\open_bench\paired_preauth_extracted.json"), "paired_preauth_bill"),
    (Path(r"D:\ecoin-stack\tmp\open_bench\new_desktop_paired_extracted.json"), "desktop_new_2025_paired"),
    (Path(r"D:\ecoin-stack\tmp\open_bench\batch_next_100_extracted.json"), "batch_next_100_paired"),
]

ORTHO_RE = re.compile(r"\b(fracture|fx\b|femur|femoral|tibia|tibial|fibula|humerus|radius|ulna|orif|nail|implant|plate|screw|arthroplast|tkr|thr)\b", re.I)
ICU_CRIT_RE = re.compile(r"\b(icu|iccu|hdu|ventilat|sepsis|septicemia|septicaemia|shock|multi[\s\-]*organ|pancreatitis)\b", re.I)


def _flt(v: Any, lo: float = 0.0, hi: float = 1e7) -> float:
    try:
        fv = float(v)
        return fv if lo <= fv <= hi else np.nan
    except (TypeError, ValueError):
        return np.nan


def _classify_case_type(
    mode: str,
    is_med: int,
    icu_days: float,
    stay_days: float,
    clin_text: str,
) -> str:
    if mode == "ppn_package":
        return "ppn_package"
    if is_med or mode == "open_billing" and not ORTHO_RE.search(clin_text) and re.search(r"\b(medical|conservative|malaria|dengue|enteric|typhoid|fever|afi|lrti|uti|age\b|gastritis|pancreatitis|bronchitis|diarrhoea|dysentery|pneumonia)\b", clin_text, re.I):
        if (not np.isnan(icu_days) and icu_days > 0) or (not is_med and False) or ICU_CRIT_RE.search(clin_text):
            return "medical_icu"
        return "medical_ward"
    if ORTHO_RE.search(clin_text) and mode != "ppn_package":
        return "ortho_trauma"
    if mode == "grade_fee":
        if not np.isnan(stay_days) and stay_days >= 3:
            return "grade_fee_major"
        return "grade_fee_minor"
    return "surgical_open"


def build_component_dataset(out_csv: Path) -> pd.DataFrame:
    cat = _load_ppn_catalog_by_slug()
    rows: List[Dict[str, Any]] = []
    seen: set = set()

    for path, src in PAIRED_FILES:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        for k, entry in sorted(data.items()):
            pre = entry.get("preauth") or {}
            bill = entry.get("bill") or {}
            clean_name = _norm_patient(str(bill.get("patient_name") or pre.get("patient_name") or re.split(r"[\\|]", k)[-1]))
            canon_name = re.sub(r"^(?:mr|mrs|ms|miss|mm|dr|master|baby)\s+", "", clean_name).strip() or clean_name
            if not canon_name or _is_holdout_patient(clean_name) or _is_holdout_patient(canon_name):
                continue

            diag_raw = str(pre.get("diagnosis") or bill.get("diagnosis") or "").strip()
            diag_sig = re.sub(r"[^a-z0-9]+", " ", diag_raw.lower()).strip()[:40]
            sig = (canon_name, diag_sig)
            if sig in seen:
                continue
            seen.add(sig)

            hosp_raw = str(entry.get("hospital") or bill.get("hospital_name") or pre.get("hospital_name") or "").lower()
            hospital_id = 3 if ("kamal" in hosp_raw or src == "desktop_new_2025_paired") else (2 if "swayam" in hosp_raw else 1)

            ins = str(pre.get("insurer_name") or bill.get("insurer_name") or "")
            tpa = str(pre.get("tpa_name") or bill.get("tpa_name") or "")
            slug = _resolve_tpa_slug(ins, tpa)

            ops = bill.get("billed_operations") or []
            pre_procs = [str(p).strip() for p in (pre.get("planned_procedures") or []) if str(p).strip()]
            pre_procs = [re.sub(r"\s*\(?\s*(?:GRADE\s*[IVX0-9]+|\d+%)\s*\)?", "", p, flags=re.I).strip() for p in pre_procs if p]
            ttype = str(pre.get("treatment_type") or "").lower()
            is_med = int("medical" in ttype or "conservative" in ttype or (not ops and not pre_procs))
            if not pre_procs:
                pre_procs = ["conservative medical management"] if is_med else [
                    str(o.get("procedure_name") or o.get("raw_particular") or "").strip() for o in ops if isinstance(o, dict)
                ]
                pre_procs = [p for p in pre_procs if p]

            proc_txt = redact_text_pii(" | ".join(pre_procs) if pre_procs else "conservative medical management")
            diag_txt = redact_text_pii(diag_raw) or "none"
            clin_text = f"{proc_txt} {diag_txt}"
            sim, hm = _best_ppn_similarity(proc_txt, slug, cat) if pre_procs and not is_med else (0.0, 0)
            bops_txt = " | ".join(str(o.get("procedure_name") or "") for o in ops if isinstance(o, dict)) or proc_txt
            mode, _g = _classify_bill_ops(ops, slug, bops_txt, hm, diag_txt)
            if not mode:
                continue

            stay = _flt(bill.get("stay_days"), 1, 30)
            icu = _flt(bill.get("icu_days"), 0, 30)
            if np.isnan(icu):
                icu = 0.0
            case_type = _classify_case_type(mode, is_med, icu, stay, clin_text)

            tot = _flt(bill.get("total_bill_amount"), 1000, 1_500_000)
            pre_est = _flt(pre.get("preauth_estimated_amount"), 1000, 1_500_000)
            pharm = _flt(bill.get("pharmacy_total"), 0, 1_000_000)
            lab = _flt(bill.get("investigation_total"), 0, 500_000)
            if not np.isnan(pharm) and pharm == 0:
                pharm = np.nan
            if not np.isnan(lab) and lab == 0:
                lab = np.nan

            anc_tot = np.nan
            if not np.isnan(pharm) or not np.isnan(lab):
                anc_tot = (0.0 if np.isnan(pharm) else pharm) + (0.0 if np.isnan(lab) else lab)
            anc_day = (anc_tot / stay) if (not np.isnan(anc_tot) and not np.isnan(stay) and stay > 0) else np.nan
            pharm_day = (pharm / stay) if (not np.isnan(pharm) and not np.isnan(stay) and stay > 0) else np.nan
            lab_day = (lab / stay) if (not np.isnan(lab) and not np.isnan(stay) and stay > 0) else np.nan
            ratio = (tot / pre_est) if (not np.isnan(tot) and not np.isnan(pre_est) and pre_est > 0) else np.nan

            ward_raw = str(pre.get("room_category_raw") or bill.get("room_category") or "deluxe").lower()
            ward = "single" if "single" in ward_raw else ("twin" if "twin" in ward_raw or "semi" in ward_raw else ("multi" if "multi" in ward_raw or "general" in ward_raw else "deluxe"))

            rows.append({
                "case_uid": mask_identifier(k, "CMP"),
                "patient_group_id": mask_identifier(canon_name, "PT"),
                "source": src,
                "hospital_id": hospital_id,
                "tpa_slug": slug,
                "billing_mode": mode,
                "case_type": case_type,
                "approach": _infer_approach(clin_text),
                "ward_room": ward,
                "is_medical": is_med,
                "icu_days": icu,
                "stay_days": stay,
                "num_procedures": max(1, len(pre_procs)),
                "tariff_match_score": sim,
                "procedures_text": proc_txt or "none",
                "diagnosis_text": diag_txt or "none",
                "preauth_est": pre_est,
                "total_bill": tot,
                "pharmacy_total": pharm,
                "investigation_total": lab,
                "pharmacy_per_day": round(pharm_day, 0) if not np.isnan(pharm_day) else np.nan,
                "investigation_per_day": round(lab_day, 0) if not np.isnan(lab_day) else np.nan,
                "ancillary_per_day": round(anc_day, 0) if not np.isnan(anc_day) else np.nan,
                "pre_to_final_ratio": round(ratio, 3) if not np.isnan(ratio) else np.nan,
            })

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def _summarize(s: pd.Series) -> Dict[str, Any] | None:
    vals = s.dropna()
    if len(vals) == 0:
        return None
    return {
        "n": int(len(vals)),
        "p25": int(round(float(vals.quantile(0.25)))),
        "median": int(round(float(vals.median()))),
        "mean": int(round(float(vals.mean()))),
        "p75": int(round(float(vals.quantile(0.75)))),
    }


def _summarize_float(s: pd.Series) -> Dict[str, Any] | None:
    vals = s.dropna()
    if len(vals) == 0:
        return None
    return {
        "n": int(len(vals)),
        "p25": round(float(vals.quantile(0.25)), 2),
        "median": round(float(vals.median()), 2),
        "mean": round(float(vals.mean()), 2),
        "p75": round(float(vals.quantile(0.75)), 2),
    }


def main() -> None:
    out_csv = LAB_ROOT / "data/processed/component_cost_cases.csv"
    models_dir = LAB_ROOT / "models/artifacts"
    df = build_component_dataset(out_csv)

    stats: Dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_cases": int(len(df)),
        "by_hospital_case_type": {},
    }

    for (hid, ctype), g in df.groupby(["hospital_id", "case_type"]):
        key = f"{int(hid)}|{ctype}"
        stats["by_hospital_case_type"][key] = {
            "hospital_id": int(hid),
            "case_type": str(ctype),
            "n_cases": int(len(g)),
            "stay_days": _summarize_float(g["stay_days"]),
            "total_bill": _summarize(g["total_bill"]),
            "pharmacy_per_day": _summarize(g["pharmacy_per_day"]),
            "investigation_per_day": _summarize(g["investigation_per_day"]),
            "ancillary_per_day": _summarize(g["ancillary_per_day"]),
            "pre_to_final_ratio": _summarize_float(g["pre_to_final_ratio"]),
        }

    # Train p25 / p50 / p75 quantile models for ancillary_per_day on non-PPN cases
    q_df = df[(df["billing_mode"] != "ppn_package") & (df["ancillary_per_day"].notna())].copy().reset_index(drop=True)
    num_cols = ["hospital_id", "is_medical", "icu_days", "stay_days", "num_procedures", "tariff_match_score"]
    cat_cols = ["tpa_slug", "case_type", "approach", "ward_room"]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="unknown")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ("proc", TfidfVectorizer(max_features=120, ngram_range=(1, 2)), "procedures_text"),
        ("diag", TfidfVectorizer(max_features=100, ngram_range=(1, 2)), "diagnosis_text"),
    ])

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(q_df, q_df["ancillary_per_day"], groups=q_df["patient_group_id"]))
    tr_q, te_q = q_df.iloc[tr_idx], q_df.iloc[te_idx]
    y_tr = np.log1p(tr_q["ancillary_per_day"].to_numpy(dtype=float))
    y_te = te_q["ancillary_per_day"].to_numpy(dtype=float)

    bundles = {}
    q_metrics = {}
    for q_name, alpha in [("p25", 0.25), ("p50", 0.50), ("p75", 0.75)]:
        pipe = Pipeline([
            ("prep", prep),
            ("model", GradientBoostingRegressor(loss="quantile", alpha=alpha, n_estimators=160, max_depth=3, learning_rate=0.05, random_state=42)),
        ])
        pipe.fit(tr_q, y_tr)
        pred_te = np.expm1(np.clip(pipe.predict(te_q), 0, 14))
        q_metrics[q_name] = {"mae_per_day_inr": int(round(mean_absolute_error(y_te, pred_te)))}
        if q_name == "p25":
            p25_te = pred_te
        elif q_name == "p75":
            p75_te = pred_te
        # Refit on full q_df for artifact
        pipe.fit(q_df, np.log1p(q_df["ancillary_per_day"].to_numpy(dtype=float)))
        bundles[q_name] = pipe

    coverage = float(np.mean((y_te >= p25_te) & (y_te <= p75_te)) * 100.0)
    stats["quantile_model"] = {
        "n_total": int(len(q_df)),
        "n_train": int(len(tr_q)),
        "n_test": int(len(te_q)),
        "metrics": q_metrics,
        "p25_p75_coverage_pct": round(coverage, 1),
    }

    joblib.dump(bundles, models_dir / "ancillary_per_day_quantiles.joblib")
    (models_dir / "cost_component_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
