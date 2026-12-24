"""Train fast, leakage-free tabular ML models (Random Forest & XGBoost) for ECOIN.

Predicts three structured clinical/billing targets from pre-auth inputs:
  1. billing_mode: ppn_package vs grade_fee vs open_billing
  2. surgical_grade: principal surgical grade (1-10)
  3. expected_stay_days: expected hospital length of stay (days)

Rupee calculations are NEVER learned by ML — they remain 100% deterministic in
`hp_master_hospital_price` so tariff schedule updates take effect immediately.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from utils.privacy import mask_identifier, redact_text_pii

BILLING_MODES = ("ppn_package", "grade_fee", "open_billing")

HOLDOUT_PATIENTS = {
    "aashishkumar pandey", "aashishkumar suryanarayan pandey", "aman sachin sonar",
    "anuja suryawanshi", "anuja sudhir suryawanshi", "dadarao jadhav",
    "madan mohan gupta", "mohammad asif ansari", "nikhil kakade",
    "pooja daddekar", "rabish chaubey",
    "neha tarlekar", "dipesh sahani", "gitesh pagar", "gaurav singh",
    "sunanda gate", "sunanda gautam gate", "firoz ali shaikh",
    "md abubakar shaikh", "abubkar shaikh", "muhmmad ijahar",
    "balasubramaniam mahadevan", "aakash sakpal",
    "ketan kumar fatnani", "amit nana sawant", "deepak dattaram salvi", "manisha sanjay gage",
}


def _norm_patient(name: str) -> str:
    return re.sub(r"[^a-z]+", " ", (name or "").lower()).strip()


def _is_holdout_patient(clean_name: str) -> bool:
    return any(h in clean_name for h in HOLDOUT_PATIENTS)


def _resolve_tpa_slug(insurer_name: str, tpa_name: str) -> str:
    blob = f"{tpa_name or ''} {insurer_name or ''}".lower()
    mapping = [
        ("star", "star_health"), ("medi assist", "medi_assist"), ("mediassist", "medi_assist"),
        ("fhpl", "fhpl"), ("family health plan", "fhpl"), ("paramount", "paramount"),
        ("health india", "health_india"), ("healthindia", "health_india"),
        ("volo", "volo"), ("ericson", "ericsson"), ("ericsson", "ericsson"),
        ("aditya birla", "aditya_birla"), ("care health", "care_health"),
        ("niva bupa", "niva_bupa"), ("sbi", "sbi"), ("navi", "navi"),
        ("tata aig", "tata_aig"), ("manipal", "manipal_cigna"),
        ("universal sompo", "universal_sompo"), ("reliance", "reliance"),
        ("future generali", "future_generali"), ("chola", "chola"), ("good health", "good_health"),
    ]
    for needle, slug in mapping:
        if needle in blob:
            return slug
    return "standard_price"


def _classify_bill_ops(
    ops: List[Dict[str, Any]],
    slug: str,
    proc_txt: str,
    has_match: int,
    diag_txt: str = "",
) -> Tuple[Optional[str], float]:
    """Infer billing_mode and principal surgical_grade from extracted bill operation lines."""
    op_strings = [
        str(o.get("raw_particular") or o.get("service") or o.get("procedure_name") or "")
        for o in ops if isinstance(o, dict)
    ]
    joined = " | ".join(op_strings)
    grade_nums: List[int] = []
    for o in ops:
        if not isinstance(o, dict):
            continue
        for src in (o.get("grade_text"), o.get("raw_particular"), o.get("service")):
            if not src:
                continue
            m = re.search(r"G[AR]{2}DE\s*(\d+)", str(src), re.I)
            if m:
                grade_nums.append(int(m.group(1)))
            m2 = re.search(r"G[AR]{2}DE\s*(X|IX|VIII|VII|VI|V|IV|III|II|I)\b", str(src), re.I)
            if m2:
                grade_nums.append(["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"].index(m2.group(1).upper()))
    g_num = float(max(grade_nums)) if grade_nums else np.nan

    is_itemized_open = bool(re.search(
        r"\b(surgeon charges|anesthesia charges|ot charges|ot assistant|procedures charges|bone marrow)\b",
        joined,
        re.I,
    ))
    has_ppn_code = any(bool(o.get("ppn_code")) for o in ops if isinstance(o, dict)) or bool(re.search(r"\bppn\b|\bpackage charges\b", joined, re.I))
    has_non_grade_op = any(
        not re.search(r"G[AR]{2}DE\s*(?:[0-9]+|X|IX|VIII|VII|VI|V|IV|III|II|I)\b", s, re.I)
        and not re.search(r"\b(implant|surgeon|anesthesia|ot )\b", s, re.I)
        for s in op_strings if s.strip()
    )

    if not op_strings or is_itemized_open:
        return "open_billing", g_num
    if slug == "star_health":
        return ("ppn_package" if (has_ppn_code or has_match) else "open_billing"), np.nan
    if has_ppn_code or (has_non_grade_op and has_match):
        return "ppn_package", g_num
    if grade_nums:
        return "grade_fee", g_num
    if has_match:
        return "ppn_package", g_num
    return "open_billing", g_num

CAT_FEATURES = ["tpa_slug", "approach", "ward_room"]
NUM_FEATURES = ["age", "num_procedures", "num_comorbidities", "complication_flag", "redo_surgery_flag", "tariff_match_score", "has_tariff_match"]
TEXT_PROC_COL = "procedures_text"
TEXT_DIAG_COL = "diagnosis_text"
TEXT_COMORB_COL = "comorbidities_text"


def _mariadb_query(sql: str, mariadb_exe: str = r"D:\ecoin-stack\db\mariadb-11.4.5-winx64\bin\mariadb.exe") -> List[str]:
    """Run a read-only SQL query against local MariaDB and return output lines."""
    out = subprocess.check_output(
        [mariadb_exe, "-u", "root", "-p123", "sql_hospital_fftp_in", "-B", "-N", "-e", sql],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return out.splitlines()


def _read_log_text(path: Path) -> str:
    """Read PowerShell Tee-Object (UTF-16 BOM) or UTF-8 log files cleanly."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def _infer_approach(text: str) -> str:
    t = (text or "").lower()
    if re.search(r"\b(?:laparoscop\w*|lap|evlt|laser|endovenous|rfa|hysteroscop\w*|cystoscop\w*|urs|ursl|rirs|turp)\b", t):
        return "lap_endo"
    if re.search(r"\b(?:open|laparotom\w*|orif|incision)\b", t):
        return "open"
    return "unknown"


def _parse_age(dob_str: str, ai: Dict[str, Any]) -> Optional[float]:
    insured = ai.get("insured_persons") or []
    if isinstance(insured, list) and insured and isinstance(insured[0], dict):
        raw_age = insured[0].get("age")
        val = raw_age.get("value") if isinstance(raw_age, dict) else raw_age
        if val is not None:
            m = re.search(r"\d+", str(val))
            if m:
                age = float(m.group(0))
                if 0 < age < 115:
                    return age
    if dob_str and dob_str != "NULL":
        m = re.match(r"(\d{4})-\d{2}-\d{2}", dob_str.strip())
        if m:
            yr = int(m.group(1))
            if 1910 <= yr <= 2026:
                return float(2026 - yr)
    return None


def _extract_grade_num(adj: Dict[str, Any]) -> Optional[int]:
    lns = adj.get("pricing_lines") or []
    cands = (
        [adj.get("surgical_grade")]
        + [p.get("grade") for p in (adj.get("procedure_grades") or []) if isinstance(p, dict)]
        + [f"{l.get('procedure_name', '')} {l.get('notes', '')}" for l in lns if isinstance(l, dict)]
    )
    for src in cands:
        if not src:
            continue
        m = re.search(r"Grade\s*(\d+)", str(src), re.I)
        if m:
            g = int(m.group(1))
            if 1 <= g <= 10:
                return g
        m2 = re.search(r"Grade\s*(X|IX|VIII|VII|VI|V|IV|III|II|I)\b", str(src), re.I)
        if m2:
            return ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"].index(m2.group(1).upper())
    return None


def _load_ppn_catalog_by_slug() -> Dict[str, List[str]]:
    lines = _mariadb_query(
        "SELECT price_slug, procedure_name FROM hp_master_hospital_price "
        "WHERE hospital_id = 1 AND deleted_at IS NULL AND row_type = 'ppn_package' AND procedure_name IS NOT NULL"
    )
    out: Dict[str, List[str]] = {}
    for ln in lines:
        parts = ln.split("\t", 1)
        if len(parts) == 2:
            out.setdefault(parts[0].strip(), []).append(parts[1].strip().lower())
    return out


def _best_ppn_similarity(procedures_text: str, slug: str, catalog_by_slug: Dict[str, List[str]]) -> Tuple[float, int]:
    cands = catalog_by_slug.get(slug) or catalog_by_slug.get("standard_price") or []
    if not cands or not procedures_text.strip():
        return 0.0, 0
    proc_parts = [p.strip().lower() for p in re.split(r"[|;,+]", procedures_text) if p.strip()]
    if not proc_parts:
        proc_parts = [procedures_text.lower()]
    best = 0.0
    for p in proc_parts:
        ptoks = set(re.findall(r"[a-z0-9]+", p))
        if not ptoks:
            continue
        for c in cands:
            ctoks = set(re.findall(r"[a-z0-9]+", c))
            if not ctoks:
                continue
            jacc = len(ptoks & ctoks) / len(ptoks | ctoks)
            seq = SequenceMatcher(None, p, c).ratio()
            score = 0.65 * jacc + 0.35 * seq
            if score > best:
                best = score
    return round(best, 4), int(best >= 0.45)


def build_structured_dataset(
    out_csv: Path,
    aug_log_path: Optional[Path] = Path(r"D:\ecoin-stack\tmp\import_train.log"),
    dry_run_log_path: Optional[Path] = Path(r"D:\ecoin-stack\tmp\dry_run_train.log"),
) -> pd.DataFrame:
    """Build anonymized tabular training dataset from local MariaDB + reviewed Final Bills."""
    catalog_by_slug = _load_ppn_catalog_by_slug()
    sql = (
        "SELECT id, LOWER(TRIM(patient_name)), dob, gender, "
        "REPLACE(TO_BASE64(ai_result), '\n', '') "
        "FROM hp_panel_admission WHERE deleted_at IS NULL AND ai_result IS NOT NULL"
    )
    records: List[Dict[str, Any]] = []
    seen_patients: set = set()

    for line in _mariadb_query(sql):
        parts = line.split("\t", 4)
        if len(parts) < 5:
            continue
        adm_id, pname_norm, dob, gender, b64 = parts
        clean_name = re.sub(r"[^a-z]+", " ", pname_norm).strip()
        seen_patients.add(clean_name)
        ai = json.loads(base64.b64decode(b64).decode("utf-8"))
        adj = ai.get("treatment_adjudication") or {}
        med = ai.get("medical") or {}

        mode = str(adj.get("billing_mode") or "").strip()
        if mode not in BILLING_MODES:
            continue
        if _is_holdout_patient(clean_name):
            continue

        proc_list = []
        for p in med.get("procedures") or []:
            val = p.get("value") if isinstance(p, dict) else p
            if val:
                proc_list.append(str(val).strip())
        if not proc_list and adj.get("treatment_name"):
            proc_list = [str(adj["treatment_name"]).strip()]

        procedures_text = redact_text_pii(" | ".join(proc_list))
        diag_raw = (med.get("diagnosis") or {}).get("value") if isinstance(med.get("diagnosis"), dict) else med.get("diagnosis")
        if not diag_raw:
            diag_raw = adj.get("diagnosis") or ""
        diagnosis_text = redact_text_pii(str(diag_raw or ""))

        comorbs = []
        for c in med.get("pre_existing_diseases") or []:
            val = c.get("value") if isinstance(c, dict) else c
            if val:
                comorbs.append(str(val).strip())
        comorbidities_text = redact_text_pii(" | ".join(comorbs))

        tpa_slug = str(adj.get("pricing_price_slug") or "standard_price").strip() or "standard_price"
        ward_room = str(adj.get("pricing_room_category") or "multi").strip() or "multi"
        age = _parse_age(dob, ai)
        grade_num = _extract_grade_num(adj)
        stay_days = adj.get("expected_stay_days")
        stay_val = float(stay_days) if stay_days not in (None, "", 0) else np.nan
        sim, has_match = _best_ppn_similarity(procedures_text, tpa_slug, catalog_by_slug)
        combined_text = f"{procedures_text} {diagnosis_text}".lower()
        med_surgeries = [s for s in (med.get("surgeries") or []) if s]
        is_non_surg_db = (
            mode == "grade_fee"
            and grade_num is None
            and not med_surgeries
            and not re.search(r"\b(?:surg|operat|lap|excision|plasty|repair|ectomy|scopy|reduction|fixation|orif|abscess|cyst)\b", combined_text)
        )
        if is_non_surg_db:
            mode = "open_billing"

        records.append({
            "case_uid": mask_identifier(f"adm_{adm_id}", "CASE"),
            "patient_group_id": mask_identifier(clean_name or adm_id, "PT"),
            "source": "db_admission",
            "tpa_slug": tpa_slug,
            "procedures_text": procedures_text,
            "diagnosis_text": diagnosis_text,
            "approach": _infer_approach(combined_text),
            "comorbidities_text": comorbidities_text,
            "age": age if age is not None else np.nan,
            "ward_room": ward_room,
            "num_procedures": max(1, len(proc_list)),
            "num_comorbidities": len(comorbs),
            "complication_flag": int(bool(re.search(r"\b(?:abscess|peritonitis|sepsis|ruptur|torsion|haemoperiton|hemoperiton)\b", combined_text))),
            "redo_surgery_flag": int(bool(re.search(r"\b(?:redo|recurrent|re-?explor)\b", combined_text))),
            "tariff_match_score": sim,
            "has_tariff_match": has_match,
            "billing_mode": mode,
            "surgical_grade": float(grade_num) if grade_num is not None else np.nan,
            "expected_stay_days": stay_val,
        })

    # Augment billing_mode / surgical_grade from reviewed August 2026 Final Bills (non-overlapping patients)
    if aug_log_path and aug_log_path.exists() and dry_run_log_path and dry_run_log_path.exists():
        dry_ops: Dict[str, List[str]] = {}
        cur_p = ""
        for ln in _read_log_text(dry_run_log_path).splitlines():
            m_pat = re.search(r"Patient:\s*([^|]+)\|", ln)
            if m_pat:
                cur_p = re.sub(r"[^a-z]+", " ", m_pat.group(1).lower()).strip()
                dry_ops.setdefault(cur_p, [])
            elif cur_p and ln.strip().startswith("op:"):
                dry_ops[cur_p].append(ln.strip()[3:].strip())

        for ln in _read_log_text(aug_log_path).splitlines():
            m_pat = re.search(r"Patient:\s*([^|]+)\|.*Room:\s*(\S+)", ln)
            if m_pat:
                cur_p = re.sub(r"[^a-z]+", " ", m_pat.group(1).lower()).strip()
                cur_room = m_pat.group(2).strip().lower()
                continue
            m_t = re.search(r"Tariff \[([^\]]+)\]:\s*learned \d+ rule\(s\) -> (.+)", ln)
            if m_t and cur_p and cur_p not in seen_patients and not _is_holdout_patient(cur_p):
                slug = m_t.group(1).strip()
                rules_txt = m_t.group(2).strip()
                ops = dry_ops.get(cur_p, [])
                proc_names = [re.sub(r"\s+rate=.*$", "", o).strip() for o in ops]
                proc_names = [re.sub(r"\s*\(?\s*(?:GRADE\s*[IVX0-9]+|\d+%)\s*\)?", "", p, flags=re.I).strip() for p in proc_names]
                proc_names = [p for p in proc_names if p]
                is_consult_only = "Consultation tier:" in rules_txt and "->" not in rules_txt.replace("-> Consultation", "")
                if is_consult_only and not proc_names:
                    proc_txt = "conservative medical management"
                    sim, has_match = 0.0, 0
                    mode = "open_billing"
                    g_num = np.nan
                else:
                    if not proc_names:
                        continue
                    has_ppn = "PPN " in rules_txt
                    mode = "open_billing" if slug == "star_health" and not has_ppn else ("ppn_package" if has_ppn else "grade_fee")
                    g_m = re.search(r"Grade\s*(\d+)", rules_txt, re.I)
                    g_num = float(g_m.group(1)) if g_m else np.nan
                    proc_txt = redact_text_pii(" | ".join(proc_names))
                    sim, has_match = _best_ppn_similarity(proc_txt, slug, catalog_by_slug)
                seen_patients.add(cur_p)
                records.append({
                    "case_uid": mask_identifier(f"aug_{cur_p}", "CASE"),
                    "patient_group_id": mask_identifier(cur_p, "PT"),
                    "source": "august_final_bill",
                    "tpa_slug": slug,
                    "procedures_text": proc_txt,
                    "diagnosis_text": "",
                    "approach": _infer_approach(proc_txt),
                    "comorbidities_text": "",
                    "age": np.nan,
                    "ward_room": cur_room if cur_room in ("multi", "twin", "single", "deluxe") else "deluxe",
                    "num_procedures": max(1, len(proc_names)),
                    "num_comorbidities": 0,
                    "complication_flag": int("abscess" in proc_txt.lower()),
                    "redo_surgery_flag": 0,
                    "tariff_match_score": sim,
                    "has_tariff_match": has_match,
                    "billing_mode": mode,
                    "surgical_grade": g_num,
                    "expected_stay_days": np.nan,
                })

    # Prefer true Day-1 Pre-Auth -> Final Bill pairs before Final-Bill-only rows
    paired_sources = [
        (Path(r"D:\ecoin-stack\tmp\open_bench\paired_preauth_extracted.json"), "paired_preauth_bill", "pair", False),
        (Path(r"D:\ecoin-stack\tmp\open_bench\new_desktop_paired_extracted.json"), "desktop_new_2025_paired", "dnew", True),
        (Path(r"D:\ecoin-stack\tmp\open_bench\batch_next_100_extracted.json"), "batch_next_100_paired", "b100", False),
    ]
    seen_case_sigs: set = set()
    for paired_path, paired_source, uid_prefix, allow_distinct_diag in paired_sources:
        if not paired_path.exists():
            continue
        paired_map = json.loads(paired_path.read_text(encoding="utf-8-sig"))
        for pt_key, entry in sorted(paired_map.items()):
            pre = entry.get("preauth") or {}
            bill = entry.get("bill") or {}
            clean_name = _norm_patient(str(bill.get("patient_name") or pre.get("patient_name") or re.split(r"[\\|]", pt_key)[-1]))
            canon_name = re.sub(r"^(?:mr|mrs|ms|miss|mm|dr|master|baby)\s+", "", clean_name).strip() or clean_name
            diag_raw = str(pre.get("diagnosis") or bill.get("diagnosis") or "").strip()
            diag_sig = re.sub(r"[^a-z0-9]+", " ", diag_raw.lower()).strip()[:40]
            if not clean_name or _is_holdout_patient(clean_name) or _is_holdout_patient(canon_name):
                continue
            if allow_distinct_diag:
                if (canon_name, diag_sig) in seen_case_sigs:
                    continue
            elif clean_name in seen_patients:
                continue
            ops = bill.get("billed_operations") or []
            consults = bill.get("consultation_lines") or []
            if not ops and not consults and not bill.get("total_bill_amount"):
                continue

            ins_pre = str(pre.get("insurer_name") or bill.get("insurer_name") or "")
            tpa_pre = str(pre.get("tpa_name") or bill.get("tpa_name") or "")
            slug = _resolve_tpa_slug(ins_pre, tpa_pre)

            pre_procs = [str(p).strip() for p in (pre.get("planned_procedures") or []) if str(p).strip()]
            pre_procs = [re.sub(r"\s*\(?\s*(?:GRADE\s*[IVX0-9]+|\d+%)\s*\)?", "", p, flags=re.I).strip() for p in pre_procs if p]
            if not pre_procs:
                ttype = str(pre.get("treatment_type") or "").lower()
                if "medical" in ttype or "conservative" in ttype:
                    pre_procs = ["conservative medical management"]
                else:
                    pre_procs = [str(o.get("procedure_name") or o.get("raw_particular") or "").strip() for o in ops if isinstance(o, dict)]
                    pre_procs = [p for p in pre_procs if p]

            proc_txt = redact_text_pii(" | ".join(pre_procs) if pre_procs else "conservative medical management")
            diag_txt = redact_text_pii(diag_raw)
            comorbs = [str(c).strip() for c in (pre.get("comorbidities") or []) if str(c).strip()]
            comorb_txt = redact_text_pii(" | ".join(comorbs))

            sim, has_match = _best_ppn_similarity(proc_txt, slug, catalog_by_slug) if pre_procs else (0.0, 0)
            bill_ops_txt = " | ".join(str(o.get("procedure_name") or o.get("raw_particular") or "").strip() for o in ops if isinstance(o, dict)) or proc_txt
            mode, g_num = _classify_bill_ops(ops, slug, bill_ops_txt, has_match, diag_txt)
            if mode not in BILLING_MODES:
                continue

            ward_raw = str(pre.get("room_category_raw") or bill.get("room_category") or "deluxe").strip().lower()
            ward_norm = (
                "single" if "single" in ward_raw else
                ("twin" if "twin" in ward_raw or "semi" in ward_raw else
                 ("multi" if "multi" in ward_raw or "general" in ward_raw else "deluxe"))
            )
            stay = bill.get("stay_days")
            stay_val = float(stay) if stay not in (None, "", 0) and 1 <= float(stay) <= 30 else np.nan
            raw_age = pre.get("age")
            age_val = float(raw_age) if raw_age not in (None, "") and 0 < float(raw_age) < 115 else np.nan
            seen_patients.add(clean_name)
            seen_case_sigs.add((canon_name, diag_sig))
            records.append({
                "case_uid": mask_identifier(f"{uid_prefix}_{pt_key}", "CASE"),
                "patient_group_id": mask_identifier(canon_name, "PT"),
                "source": paired_source,
                "tpa_slug": slug,
                "procedures_text": proc_txt,
                "diagnosis_text": diag_txt,
                "approach": _infer_approach(f"{proc_txt} {diag_txt}"),
                "comorbidities_text": comorb_txt,
                "age": age_val,
                "ward_room": ward_norm,
                "num_procedures": max(1, len(pre_procs)),
                "num_comorbidities": len(comorbs),
                "complication_flag": int(bool(re.search(r"\b(?:abscess|sepsis|peritonitis|dengue|malaria|acs|dcmp)\b", f"{proc_txt} {diag_txt}", re.I))),
                "redo_surgery_flag": int(bool(re.search(r"\b(?:redo|recurrent|re-?explor)\b", f"{proc_txt} {diag_txt}", re.I))),
                "tariff_match_score": sim,
                "has_tariff_match": has_match,
                "billing_mode": mode,
                "surgical_grade": g_num,
                "expected_stay_days": stay_val,
            })

    # Augment from extracted Final Bills (D:\patient 2024-2025 and extra 2025-2026 batches)
    bill_sources = [
        (Path(r"D:\ecoin-stack\tmp\open_bench\bills_24_25_extracted.json"), "pt_2024_2025_bill", "pt24"),
        (Path(r"D:\ecoin-stack\tmp\open_bench\bills_extra_extracted.json"), "pt_2025_2026_bill", "ptx"),
    ]
    for src_path, src_name, uid_prefix in bill_sources:
        if not src_path.exists():
            continue
        extracted_map = json.loads(src_path.read_text(encoding="utf-8-sig"))
        for pt_key, entry in sorted(extracted_map.items()):
            bill = entry.get("bill") or {}
            clean_name = _norm_patient(str(bill.get("patient_name") or re.split(r"[\\|]", pt_key)[-1]))
            if not clean_name or clean_name in seen_patients or _is_holdout_patient(clean_name):
                continue
            ops = bill.get("billed_operations") or []
            consults = bill.get("consultation_lines") or []
            diag = str(bill.get("diagnosis") or "").strip()
            if not ops and not consults and not diag:
                continue
            slug = str(entry.get("slug") or _resolve_tpa_slug(str(bill.get("insurer_name") or ""), str(bill.get("tpa_name") or "")))
            raw_procs = [str(o.get("procedure_name") or o.get("raw_particular") or "").strip() for o in ops if isinstance(o, dict)]
            raw_procs = [re.sub(r"\s*\(?\s*(?:GRADE\s*[IVX0-9]+|\d+%)\s*\)?", "", p, flags=re.I).strip() for p in raw_procs if p]
            if not raw_procs:
                raw_procs = [str(p).strip() for p in (bill.get("procedures_performed") or []) if str(p).strip()]
            proc_txt = redact_text_pii(" | ".join(raw_procs) if raw_procs else "conservative medical management")
            diag_txt = redact_text_pii(diag)
            sim, has_match = _best_ppn_similarity(proc_txt, slug, catalog_by_slug) if raw_procs else (0.0, 0)
            mode, g_num = _classify_bill_ops(ops, slug, proc_txt, has_match, diag_txt)
            if mode not in BILLING_MODES:
                continue
            ward = str(bill.get("room_category") or "deluxe").strip().lower()
            ward_norm = ward if ward in ("multi", "twin", "single", "deluxe") else "deluxe"
            stay = bill.get("stay_days")
            stay_val = float(stay) if stay not in (None, "", 0) and 1 <= float(stay) <= 30 else np.nan
            seen_patients.add(clean_name)
            records.append({
                "case_uid": mask_identifier(f"{uid_prefix}_{pt_key}", "CASE"),
                "patient_group_id": mask_identifier(clean_name, "PT"),
                "source": src_name,
                "tpa_slug": slug,
                "procedures_text": proc_txt,
                "diagnosis_text": diag_txt,
                "approach": _infer_approach(f"{proc_txt} {diag_txt}"),
                "comorbidities_text": "",
                "age": np.nan,
                "ward_room": ward_norm,
                "num_procedures": max(1, len(raw_procs)),
                "num_comorbidities": 0,
                "complication_flag": int(bool(re.search(r"\b(?:abscess|sepsis|peritonitis|dengue|malaria|acs|dcmp)\b", f"{proc_txt} {diag_txt}", re.I))),
                "redo_surgery_flag": 0,
                "tariff_match_score": sim,
                "has_tariff_match": has_match,
                "billing_mode": mode,
                "surgical_grade": g_num,
                "expected_stay_days": stay_val,
            })

    # Augment from May/July 2026 extracted bill_truth.json files (excluding holdouts)
    drive_dl_root = Path(r"C:\Users\Admin\Documents\GitHub\hospital_ai\writable\_drive_dl")
    if drive_dl_root.exists():
        for tf in sorted(drive_dl_root.glob("*/split/bill_truth.json")):
            raw_txt = tf.read_text(encoding="utf-8-sig", errors="replace").strip()
            if not raw_txt:
                continue
            try:
                bt = json.loads(raw_txt)
            except Exception:
                continue
            folder = tf.parent.parent.name
            clean_name = _norm_patient(str(bt.get("patient_name") or folder.split("__")[-1]))
            if not clean_name or clean_name in seen_patients or _is_holdout_patient(clean_name):
                continue
            ops = bt.get("operation_lines") or []
            notes = str(bt.get("notes") or "")
            if not ops and not bt.get("total_bill_amount"):
                continue
            slug = _resolve_tpa_slug(str(bt.get("insurer_name") or ""), str(bt.get("tpa_name") or ""))
            raw_procs = [str(o.get("service") or "").strip() for o in ops if isinstance(o, dict) and str(o.get("service") or "").strip()]
            raw_procs = [re.sub(r"\s*\(?\s*(?:G[AR]{2}DE\s*[IVX0-9]+|\d+%)\s*\)?", "", p, flags=re.I).strip() for p in raw_procs]
            raw_procs = [p for p in raw_procs if p]
            proc_txt = redact_text_pii(" | ".join(raw_procs) if raw_procs else "conservative medical management")
            diag_txt = redact_text_pii(notes)
            sim, has_match = _best_ppn_similarity(proc_txt, slug, catalog_by_slug) if raw_procs else (0.0, 0)
            mode, g_num = _classify_bill_ops(ops, slug, proc_txt, has_match, diag_txt)
            if mode not in BILLING_MODES:
                continue
            ward_raw = str(bt.get("ward_room") or "").lower()
            ward_norm = "single" if "single" in ward_raw else ("twin" if "twin" in ward_raw else ("multi" if "multi" in ward_raw or "general" in ward_raw else "deluxe"))
            seen_patients.add(clean_name)
            records.append({
                "case_uid": mask_identifier(f"drv_{folder}", "CASE"),
                "patient_group_id": mask_identifier(clean_name, "PT"),
                "source": "drive_may_july_2026",
                "tpa_slug": slug,
                "procedures_text": proc_txt,
                "diagnosis_text": diag_txt,
                "approach": _infer_approach(f"{proc_txt} {diag_txt}"),
                "comorbidities_text": "",
                "age": np.nan,
                "ward_room": ward_norm,
                "num_procedures": max(1, len(raw_procs)),
                "num_comorbidities": 0,
                "complication_flag": int(bool(re.search(r"\b(?:abscess|sepsis|peritonitis|dengue|malaria)\b", f"{proc_txt} {diag_txt}", re.I))),
                "redo_surgery_flag": 0,
                "tariff_match_score": sim,
                "has_tariff_match": has_match,
                "billing_mode": mode,
                "surgical_grade": g_num,
                "expected_stay_days": np.nan,
            })

    df = pd.DataFrame(records)
    for col in (TEXT_PROC_COL, TEXT_DIAG_COL, TEXT_COMORB_COL):
        df[col] = df[col].fillna("").astype(str).apply(lambda s: s if s.strip() else "none")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def build_preprocessor() -> ColumnTransformer:
    """Create unified sklearn ColumnTransformer over the structured + text inputs."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUM_FEATURES),
            ("cat", cat_pipe, CAT_FEATURES),
            ("proc_txt", TfidfVectorizer(max_features=160, ngram_range=(1, 2), min_df=1), TEXT_PROC_COL),
            ("diag_txt", TfidfVectorizer(max_features=120, ngram_range=(1, 2), min_df=1), TEXT_DIAG_COL),
            ("comorb_txt", TfidfVectorizer(max_features=60, ngram_range=(1, 2), min_df=1), TEXT_COMORB_COL),
        ],
        remainder="drop",
    )


def _train_billing_mode(df: pd.DataFrame, models_dir: Path) -> Dict[str, Any]:
    sub = df[df["billing_mode"].isin(BILLING_MODES)].copy().reset_index(drop=True)
    # Only include classes with >= 3 samples for stratified CV/split; handle rare open_billing cleanly
    counts = sub["billing_mode"].value_counts()
    trainable_classes = set(counts[counts >= 3].index)
    train_pool = sub[sub["billing_mode"].isin(trainable_classes)].copy().reset_index(drop=True)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(train_pool, train_pool["billing_mode"], groups=train_pool["patient_group_id"]))
    tr_df, te_df = train_pool.iloc[tr_idx], train_pool.iloc[te_idx]

    le = LabelEncoder()
    y_tr = le.fit_transform(tr_df["billing_mode"])
    y_te = le.transform(te_df["billing_mode"])
    y_all = le.transform(train_pool["billing_mode"])

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced", random_state=42),
        "xgboost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.06, subsample=0.85, colsample_bytree=0.85,
            eval_metric="logloss" if len(le.classes_) == 2 else "mlogloss", random_state=42,
        ),
    }

    metrics: Dict[str, Any] = {}
    best_name, best_score, best_pipe = "", -1.0, None
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, est in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])
        cv_f1 = float(np.mean(cross_val_score(pipe, train_pool, y_all, cv=skf, scoring="f1_macro")))
        pipe.fit(tr_df, y_tr)
        pred = pipe.predict(te_df)
        acc = float(accuracy_score(y_te, pred))
        f1 = float(f1_score(y_te, pred, average="macro"))
        metrics[name] = {"test_accuracy": round(acc, 4), "test_f1_macro": round(f1, 4), "cv5_f1_macro": round(cv_f1, 4)}
        if (f1, cv_f1) > (best_score, -1.0):
            best_score = f1
            best_name = name
            best_pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])

    assert best_pipe is not None
    best_pipe.fit(train_pool, y_all)
    joblib.dump({"pipeline": best_pipe, "label_encoder": le, "classes": list(le.classes_)}, models_dir / "structured_billing_mode.joblib")
    return {
        "n_total": int(len(sub)),
        "class_distribution": {str(k): int(v) for k, v in counts.items()},
        "n_train": int(len(tr_df)),
        "n_test": int(len(te_df)),
        "best_model": best_name,
        "models": metrics,
        "note": (
            "All 3 billing_mode classes trained (>=3 samples each)"
            if len(trainable_classes) >= 3
            else "open_billing handled via deterministic Star/open rule when < 3 training samples"
        ),
    }


def _train_surgical_grade(df: pd.DataFrame, models_dir: Path) -> Dict[str, Any]:
    sub = df[df["surgical_grade"].notna()].copy().reset_index(drop=True)
    sub["grade_int"] = sub["surgical_grade"].round().astype(int).clip(1, 10)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(sub, sub["grade_int"], groups=sub["patient_group_id"]))
    tr_df, te_df = sub.iloc[tr_idx], sub.iloc[te_idx]
    y_tr = tr_df["grade_int"].to_numpy(dtype=float)
    y_te = te_df["grade_int"].to_numpy(dtype=float)

    candidates = {
        "ridge": Ridge(alpha=2.0),
        "random_forest": RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42),
        "xgboost": XGBRegressor(
            n_estimators=220, max_depth=4, learning_rate=0.06, subsample=0.85, colsample_bytree=0.85, random_state=42
        ),
    }

    metrics: Dict[str, Any] = {}
    best_name, best_mae, best_est = "", 999.0, None
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_all = sub["grade_int"].to_numpy(dtype=float)

    for name, est in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])
        cv_mae = float(-np.mean(cross_val_score(pipe, sub, y_all, cv=kf, scoring="neg_mean_absolute_error")))
        pipe.fit(tr_df, y_tr)
        raw_pred = np.clip(pipe.predict(te_df), 1.0, 10.0)
        cls_pred = np.rint(raw_pred).astype(int)
        mae = float(mean_absolute_error(y_te, raw_pred))
        exact_acc = float(np.mean(cls_pred == y_te.astype(int)))
        within1 = float(np.mean(np.abs(cls_pred - y_te.astype(int)) <= 1))
        metrics[name] = {
            "test_mae_grades": round(mae, 3),
            "test_exact_acc": round(exact_acc, 4),
            "test_within_1_acc": round(within1, 4),
            "cv5_mae_grades": round(cv_mae, 3),
        }
        if mae < best_mae:
            best_mae = mae
            best_name = name
            best_est = est

    final_pipe = Pipeline([("prep", build_preprocessor()), ("model", best_est)])
    final_pipe.fit(sub, y_all)
    joblib.dump({"pipeline": final_pipe}, models_dir / "structured_surgical_grade.joblib")
    return {
        "n_total": int(len(sub)),
        "n_train": int(len(tr_df)),
        "n_test": int(len(te_df)),
        "best_model": best_name,
        "models": metrics,
    }


def _train_stay_days(df: pd.DataFrame, models_dir: Path) -> Dict[str, Any]:
    sub = df[df["expected_stay_days"].notna()].copy().reset_index(drop=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(sub, sub["expected_stay_days"], groups=sub["patient_group_id"]))
    tr_df, te_df = sub.iloc[tr_idx], sub.iloc[te_idx]
    y_tr = tr_df["expected_stay_days"].to_numpy(dtype=float)
    y_te = te_df["expected_stay_days"].to_numpy(dtype=float)
    y_all = sub["expected_stay_days"].to_numpy(dtype=float)

    candidates = {
        "ridge": Ridge(alpha=2.0),
        "random_forest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42),
        "xgboost": XGBRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, random_state=42
        ),
    }

    metrics: Dict[str, Any] = {}
    best_name, best_mae, best_est = "", 999.0, None
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, est in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])
        cv_mae = float(-np.mean(cross_val_score(pipe, sub, y_all, cv=kf, scoring="neg_mean_absolute_error")))
        pipe.fit(tr_df, y_tr)
        pred = np.clip(pipe.predict(te_df), 1.0, 30.0)
        mae = float(mean_absolute_error(y_te, pred))
        rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
        within1 = float(np.mean(np.abs(np.rint(pred) - y_te) <= 1.0))
        metrics[name] = {
            "test_mae_days": round(mae, 3),
            "test_rmse_days": round(rmse, 3),
            "test_within_1_day_acc": round(within1, 4),
            "cv5_mae_days": round(cv_mae, 3),
        }
        if mae < best_mae:
            best_mae = mae
            best_name = name
            best_est = est

    final_pipe = Pipeline([("prep", build_preprocessor()), ("model", best_est)])
    final_pipe.fit(sub, y_all)
    joblib.dump({"pipeline": final_pipe}, models_dir / "structured_stay_days.joblib")
    return {
        "n_total": int(len(sub)),
        "n_train": int(len(tr_df)),
        "n_test": int(len(te_df)),
        "best_model": best_name,
        "models": metrics,
    }


def evaluate_on_holdout(
    models_dir: Path,
    holdout_report_path: Path = Path(r"D:\ecoin-stack\tmp\holdout_benchmark_report.json"),
) -> List[Dict[str, Any]]:
    """Evaluate trained tabular models on the 9 unseen August 2026 holdout cases."""
    if not holdout_report_path.exists():
        return []
    catalog_by_slug = _load_ppn_catalog_by_slug()
    bm_bundle = joblib.load(models_dir / "structured_billing_mode.joblib")
    gr_bundle = joblib.load(models_dir / "structured_surgical_grade.joblib")
    st_bundle = joblib.load(models_dir / "structured_stay_days.joblib")

    raw = json.loads(holdout_report_path.read_text(encoding="utf-8"))
    rows_out: List[Dict[str, Any]] = []
    for item in raw:
        gt = item.get("ground_truth") or {}
        pr = item.get("prediction") or {}
        slug = str(gt.get("actual_slug") or pr.get("pred_slug") or "standard_price")
        ops = [str(op.get("raw") or "") for op in (gt.get("billed_operations") or [])]
        proc_clean = [re.sub(r"\s*\(?\s*(?:GRADE\s*[IVX0-9]+|\d+%)\s*\)?", "", o, flags=re.I).strip() for o in ops if o.strip()]
        proc_txt = " | ".join(proc_clean)
        sim, has_match = _best_ppn_similarity(proc_txt, slug, catalog_by_slug)
        feat = pd.DataFrame([{
            "tpa_slug": slug,
            "procedures_text": proc_txt or "none",
            "diagnosis_text": "none",
            "approach": _infer_approach(proc_txt),
            "comorbidities_text": "none",
            "age": np.nan,
            "ward_room": str(gt.get("actual_room") or "deluxe"),
            "num_procedures": max(1, len(proc_clean)),
            "num_comorbidities": 0,
            "complication_flag": int("abscess" in proc_txt.lower()),
            "redo_surgery_flag": 0,
            "tariff_match_score": sim,
            "has_tariff_match": has_match,
        }])
        bm_idx = int(bm_bundle["pipeline"].predict(feat)[0])
        bm_pred = bm_bundle["label_encoder"].inverse_transform([bm_idx])[0]
        bm_prob = float(np.max(bm_bundle["pipeline"].predict_proba(feat)[0]))
        grade_pred = int(np.rint(np.clip(gr_bundle["pipeline"].predict(feat)[0], 1.0, 10.0)))
        stay_pred = round(float(np.clip(st_bundle["pipeline"].predict(feat)[0], 1.0, 30.0)), 1)

        gt_mode = str(pr.get("billing_mode") or "ppn_package")
        if any("SURGEON CHARGES" in o.upper() for o in ops):
            gt_mode = "open_billing"
        elif any("PPN" in str(ln.get("ppn_code") or "") for ln in (pr.get("lines") or [])) and gt_mode == "ppn_package":
            gt_mode = "ppn_package"

        rows_out.append({
            "case_uid": mask_identifier(item.get("patient_folder"), "HOLD"),
            "tpa_slug": slug,
            "gt_mode": gt_mode,
            "pred_mode": bm_pred,
            "mode_conf": round(bm_prob, 3),
            "pred_grade": grade_pred,
            "pred_stay_days": stay_pred,
        })
    return rows_out


def evaluate_open_bench_holdout(
    models_dir: Path,
    manifest_path: Path = Path(r"D:\ecoin-stack\tmp\open_bench\manifest_split.json"),
    rebench_path: Path = Path(r"D:\ecoin-stack\tmp\open_bench\rebench_results.json"),
    bench_path: Path = Path(r"D:\ecoin-stack\tmp\open_bench\open_bench_results.json"),
) -> List[Dict[str, Any]]:
    """Evaluate trained tabular models on the 10 unseen Open-Bench holdout cases (open/medical/non-PPN)."""
    if not manifest_path.exists():
        return []
    catalog_by_slug = _load_ppn_catalog_by_slug()
    bm_bundle = joblib.load(models_dir / "structured_billing_mode.joblib")
    gr_bundle = joblib.load(models_dir / "structured_surgical_grade.joblib")
    st_bundle = joblib.load(models_dir / "structured_stay_days.joblib")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    rebench = json.loads(rebench_path.read_text(encoding="utf-8-sig")) if rebench_path.exists() else {}
    bench = json.loads(bench_path.read_text(encoding="utf-8-sig")) if bench_path.exists() else {}

    def _txt(val: Any) -> str:
        if isinstance(val, dict):
            return str(val.get("value") or "").strip()
        return str(val or "").strip()

    rows_out: List[Dict[str, Any]] = []
    for case in manifest:
        cid = str(case.get("id") or "")
        truth = case.get("truth") or {}
        cat = str(case.get("category") or "")
        pred_rec = rebench.get(cid) or {}
        if not pred_rec or pred_rec.get("error"):
            pred_rec = bench.get(cid) or {}
        if pred_rec.get("error"):
            pred_rec = {}

        ins = str(truth.get("insurer_name") or pred_rec.get("ins_extracted") or "")
        tpa = str(truth.get("tpa_name") or pred_rec.get("tpa_extracted") or "")
        slug = _resolve_tpa_slug(ins, tpa) if (ins or tpa) else str(pred_rec.get("pricing_price_slug") or "standard_price")

        ops = truth.get("operation_lines") or []
        op_names = [str(o.get("service") or "").strip() for o in ops if isinstance(o, dict) and str(o.get("service") or "").strip()]
        proc_items = [_txt(p) for p in (pred_rec.get("procedures") or []) if _txt(p)]
        if not proc_items and _txt(pred_rec.get("treatment_name")):
            proc_items = [_txt(pred_rec.get("treatment_name"))]
        if not proc_items and op_names:
            proc_items = op_names
        if not proc_items and "medical" in cat.lower():
            proc_items = ["conservative medical management"]

        proc_txt = redact_text_pii(" | ".join(proc_items)) or "none"
        diag_txt = redact_text_pii(_txt(pred_rec.get("diagnosis")) or str(truth.get("notes") or "")) or "none"
        comorb_list = [_txt(c) for c in (pred_rec.get("comorbidities") or []) if _txt(c)]
        comorb_txt = redact_text_pii(" | ".join(comorb_list)) or "none"
        combined = f"{proc_txt} {diag_txt}"
        sim, has_match = _best_ppn_similarity(proc_txt, slug, catalog_by_slug) if proc_txt != "none" else (0.0, 0)

        ward_raw = str(truth.get("ward_room") or pred_rec.get("pricing_room_category") or "").lower()
        ward_norm = "single" if "single" in ward_raw else ("twin" if "twin" in ward_raw else ("multi" if "multi" in ward_raw else "deluxe"))

        feat = pd.DataFrame([{
            "tpa_slug": slug,
            "procedures_text": proc_txt,
            "diagnosis_text": diag_txt,
            "approach": _infer_approach(combined),
            "comorbidities_text": comorb_txt,
            "age": np.nan,
            "ward_room": ward_norm,
            "num_procedures": max(1, len(proc_items)),
            "num_comorbidities": len(comorb_list),
            "complication_flag": int(bool(re.search(r"\b(?:abscess|sepsis|peritonitis|dengue|malaria|acs|dcmp)\b", combined, re.I))),
            "redo_surgery_flag": 0,
            "tariff_match_score": sim,
            "has_tariff_match": has_match,
        }])

        bm_idx = int(bm_bundle["pipeline"].predict(feat)[0])
        bm_pred = bm_bundle["label_encoder"].inverse_transform([bm_idx])[0]
        bm_prob = float(np.max(bm_bundle["pipeline"].predict_proba(feat)[0]))
        grade_pred = int(np.rint(np.clip(gr_bundle["pipeline"].predict(feat)[0], 1.0, 10.0)))
        stay_pred = round(float(np.clip(st_bundle["pipeline"].predict(feat)[0], 1.0, 30.0)), 1)

        if "medical" in cat.lower() or "non-surgical" in cat.lower() or (truth and not ops):
            gt_mode = "open_billing"
        elif "star health" in cat.lower() and "surgery" in cat.lower():
            gt_mode = "ppn_package"
        elif "itemized open surgery" in cat.lower():
            gt_mode = "open_billing"
        else:
            gt_mode = "grade_fee"

        rows_out.append({
            "case_uid": mask_identifier(cid, "OPEN"),
            "category": cat,
            "tpa_slug": slug,
            "gt_mode": gt_mode,
            "pred_mode": bm_pred,
            "mode_conf": round(bm_prob, 3),
            "pred_grade": grade_pred,
            "pred_stay_days": stay_pred,
        })
    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ECOIN structured tabular ML models.")
    parser.add_argument("--out-csv", type=Path, default=Path("data/processed/structured_cases.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/artifacts"))
    args = parser.parse_args()

    args.models_dir.mkdir(parents=True, exist_ok=True)
    df = build_structured_dataset(args.out_csv)
    bm_res = _train_billing_mode(df, args.models_dir)
    gr_res = _train_surgical_grade(df, args.models_dir)
    st_res = _train_stay_days(df, args.models_dir)
    holdout_res = evaluate_on_holdout(args.models_dir)
    open_holdout_res = evaluate_open_bench_holdout(args.models_dir)

    summary = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "billing_mode": bm_res,
        "surgical_grade": gr_res,
        "expected_stay_days": st_res,
        "holdout_9_cases": holdout_res,
        "holdout_open_bench_10_cases": open_holdout_res,
    }
    meta_path = args.models_dir / "structured_training_metadata.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
