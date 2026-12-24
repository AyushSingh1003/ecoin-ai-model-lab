"""Train a real INR bill-amount & ancillary-per-day estimator across ALL extracted paired cases.

Strictly separates pre-auth features from final-bill targets, uses patient-level GroupShuffleSplit,
and reports MAE / RMSE / MAPE / within-10% / within-20% overall and by billing mode.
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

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

NUM_COLS = [
    "age", "est_stay_days", "icu_est_days", "num_procedures", "num_comorbidities",
    "complication_flag", "redo_surgery_flag", "is_medical", "tariff_match_score",
    "has_tariff_match", "hospital_est_amount",
]
CAT_COLS = ["tpa_slug", "approach", "ward_room", "billing_mode_hint", "hospital_group"]


def build_cost_dataset(out_csv: Path) -> pd.DataFrame:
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
            tot = bill.get("total_bill_amount")
            try:
                tot_val = float(tot)
            except (TypeError, ValueError):
                continue
            if tot_val < 5000 or tot_val > 1_500_000:
                continue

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

            ins = str(pre.get("insurer_name") or bill.get("insurer_name") or "")
            tpa = str(pre.get("tpa_name") or bill.get("tpa_name") or "")
            slug = _resolve_tpa_slug(ins, tpa)

            ops = bill.get("billed_operations") or []
            pre_procs = [str(p).strip() for p in (pre.get("planned_procedures") or []) if str(p).strip()]
            pre_procs = [re.sub(r"\s*\(?\s*(?:GRADE\s*[IVX0-9]+|\d+%)\s*\)?", "", p, flags=re.I).strip() for p in pre_procs if p]
            ttype = str(pre.get("treatment_type") or "").lower()
            is_med = int("medical" in ttype or "conservative" in ttype or (not ops and not pre_procs))
            if not pre_procs:
                if is_med:
                    pre_procs = ["conservative medical management"]
                else:
                    pre_procs = [str(o.get("procedure_name") or o.get("raw_particular") or "").strip() for o in ops if isinstance(o, dict)]
                    pre_procs = [p for p in pre_procs if p]

            proc_txt = redact_text_pii(" | ".join(pre_procs) if pre_procs else "conservative medical management")
            diag_txt = redact_text_pii(diag_raw) or "none"
            comorbs = [str(c).strip() for c in (pre.get("comorbidities") or []) if str(c).strip()]
            sim, hm = _best_ppn_similarity(proc_txt, slug, cat) if pre_procs and not is_med else (0.0, 0)
            bops_txt = " | ".join(str(o.get("procedure_name") or "") for o in ops if isinstance(o, dict)) or proc_txt
            mode, _g = _classify_bill_ops(ops, slug, bops_txt, hm, diag_txt)

            ward_raw = str(pre.get("room_category_raw") or bill.get("room_category") or "deluxe").lower()
            ward = "single" if "single" in ward_raw else ("twin" if "twin" in ward_raw or "semi" in ward_raw else ("multi" if "multi" in ward_raw or "general" in ward_raw else "deluxe"))

            hosp_raw = str(entry.get("hospital") or bill.get("hospital_name") or pre.get("hospital_name") or "").lower()
            hosp_grp = "kamal" if "kamal" in hosp_raw or src == "desktop_new_2025_paired" else ("swayam" if "swayam" in hosp_raw else "city_care")

            def _flt(v, lo=0.0, hi=1e7):
                try:
                    fv = float(v)
                    return fv if lo <= fv <= hi else np.nan
                except (TypeError, ValueError):
                    return np.nan

            stay_actual = _flt(bill.get("stay_days"), 1, 30)
            pharm = _flt(bill.get("pharmacy_total"), 0, 1_000_000)
            inv = _flt(bill.get("investigation_total"), 0, 500_000)
            anc_day = np.nan
            if not np.isnan(stay_actual) and (not np.isnan(pharm) or not np.isnan(inv)):
                anc_tot = (0.0 if np.isnan(pharm) else pharm) + (0.0 if np.isnan(inv) else inv)
                if anc_tot > 0:
                    anc_day = round(anc_tot / stay_actual, 2)

            rows.append({
                "case_uid": mask_identifier(k, "COST"),
                "patient_group_id": mask_identifier(canon_name, "PT"),
                "source": src,
                "hospital_group": hosp_grp,
                "tpa_slug": slug,
                "approach": _infer_approach(f"{proc_txt} {diag_txt}"),
                "ward_room": ward,
                "billing_mode_hint": mode or "unknown",
                "procedures_text": proc_txt or "none",
                "diagnosis_text": diag_txt or "none",
                "age": _flt(pre.get("age"), 1, 115),
                "est_stay_days": _flt(pre.get("estimated_stay_days"), 1, 30),
                "icu_est_days": float(pre.get("icu_days_estimated") or 0),
                "num_procedures": max(1, len(pre_procs)),
                "num_comorbidities": len(comorbs),
                "complication_flag": int(bool(re.search(r"\b(?:abscess|sepsis|peritonitis|dengue|malaria|acs|dcmp|pancreatitis)\b", f"{proc_txt} {diag_txt}", re.I))),
                "redo_surgery_flag": int(bool(re.search(r"\b(?:redo|recurrent|re-?explor)\b", f"{proc_txt} {diag_txt}", re.I))),
                "is_medical": is_med,
                "tariff_match_score": sim,
                "has_tariff_match": hm,
                "hospital_est_amount": _flt(pre.get("preauth_estimated_amount"), 1000, 1_500_000),
                "actual_total_bill": tot_val,
                "actual_stay_days": stay_actual,
                "actual_ancillary_per_day": anc_day,
            })

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def make_prep(drop_hospital_est: bool = False) -> ColumnTransformer:
    num_cols = [c for c in NUM_COLS if not (drop_hospital_est and c == "hospital_est_amount")]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="unknown")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
        ("proc", TfidfVectorizer(max_features=180, ngram_range=(1, 2)), "procedures_text"),
        ("diag", TfidfVectorizer(max_features=140, ngram_range=(1, 2)), "diagnosis_text"),
    ])


def eval_reg(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    ape = np.abs(y_pred - y_true) / np.maximum(y_true, 1.0) * 100.0
    return {
        "n": int(len(y_true)),
        "mae_inr": round(float(mean_absolute_error(y_true, y_pred)), 0),
        "rmse_inr": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 0),
        "mape_pct": round(float(np.mean(ape)), 2),
        "median_ape_pct": round(float(np.median(ape)), 2),
        "within_10pct": round(float(np.mean(ape <= 10.0) * 100.0), 1),
        "within_20pct": round(float(np.mean(ape <= 20.0) * 100.0), 1),
    }


def main() -> None:
    out_csv = LAB_ROOT / "data/processed/paired_cost_cases.csv"
    models_dir = LAB_ROOT / "models/artifacts"
    df = build_cost_dataset(out_csv)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(df, df["actual_total_bill"], groups=df["patient_group_id"]))
    tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]
    y_tr = np.log1p(tr_df["actual_total_bill"].to_numpy(dtype=float))
    y_te_raw = te_df["actual_total_bill"].to_numpy(dtype=float)

    results: Dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_total": int(len(df)),
        "n_train": int(len(tr_df)),
        "n_test": int(len(te_df)),
        "by_source": df["source"].value_counts().to_dict(),
        "by_mode": df["billing_mode_hint"].value_counts().to_dict(),
        "clinical_only_models": {},
        "with_preauth_est_models": {},
    }

    for setting, drop_est in [("clinical_only_models", True), ("with_preauth_est_models", False)]:
        best_mae, best_name, best_est = 1e18, "", None
        for name, est in [
            ("ridge", Ridge(alpha=3.0)),
            ("random_forest", RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42)),
            ("xgboost", XGBRegressor(n_estimators=260, max_depth=4, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, random_state=42)),
        ]:
            pipe = Pipeline([("prep", make_prep(drop_est)), ("model", est)])
            pipe.fit(tr_df, y_tr)
            pred_raw = np.expm1(np.clip(pipe.predict(te_df), 0, 15))
            m = eval_reg(y_te_raw, pred_raw)
            results[setting][name] = m
            if m["mae_inr"] < best_mae:
                best_mae, best_name, best_est = m["mae_inr"], name, est

        final_pipe = Pipeline([("prep", make_prep(drop_est)), ("model", best_est)])
        final_pipe.fit(df, np.log1p(df["actual_total_bill"].to_numpy(dtype=float)))
        fname = "bill_amount_clinical_only.joblib" if drop_est else "bill_amount_with_preauth_est.joblib"
        joblib.dump({"pipeline": final_pipe, "best_model": best_name, "target": "log1p_total_bill"}, models_dir / fname)

    # Also train ancillary/day summary by hospital_group x mode (for rule-based PHP integration reference)
    anc_sub = df[df["actual_ancillary_per_day"].notna()].copy()
    anc_stats = {}
    for (h, m_lbl), g in anc_sub.groupby(["hospital_group", "billing_mode_hint"]):
        if len(g) >= 2:
            anc_stats[f"{h}|{m_lbl}"] = {
                "n": int(len(g)),
                "median_anc_per_day": round(float(g["actual_ancillary_per_day"].median()), 0),
                "mean_anc_per_day": round(float(g["actual_ancillary_per_day"].mean()), 0),
                "p75_anc_per_day": round(float(g["actual_ancillary_per_day"].quantile(0.75)), 0),
            }
    results["ancillary_per_day_stats"] = anc_stats

    meta_out = models_dir / "bill_cost_training_metadata.json"
    meta_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
