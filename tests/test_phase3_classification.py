"""Synthetic unit tests for Phase 3 Package vs Open Bill classifiers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from classification.models import LABEL_TO_INT, RuleBasedBillingClassifier, TabularBillingClassifier
from features.case_features import enrich_leakage_free_features
from pricing_engine.tariff_loader import load_csv_tariff_master


def _make_synthetic_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n):
        is_pkg = i % 2 == 0
        if is_pkg:
            rows.append(
                {
                    "case_uid": f"SYN_{i}",
                    "diagnosis": "Symptomatic Cholelithiasis",
                    "proposed_procedure": "Laparoscopic Cholecystectomy",
                    "treatment_plan": "surgical",
                    "approach": "laparoscopic",
                    "ward_room": "twin_sharing",
                    "expected_stay_days": float(rng.integers(1, 3)),
                    "icu_days": 0.0,
                    "num_comorbidities": 0,
                    "complication_flag": 0,
                    "redo_surgery_flag": 0,
                    "insurer_name": "Bajaj Allianz",
                    "verified_billing_mode": "package_billing",
                }
            )
        else:
            rows.append(
                {
                    "case_uid": f"SYN_{i}",
                    "diagnosis": "Peritonitis with Sepsis",
                    "proposed_procedure": "Exploratory Laparotomy",
                    "treatment_plan": "surgical",
                    "approach": "open",
                    "ward_room": "single_ac",
                    "expected_stay_days": float(rng.integers(5, 11)),
                    "icu_days": float(rng.integers(1, 4)),
                    "num_comorbidities": int(rng.integers(1, 3)),
                    "complication_flag": 1,
                    "redo_surgery_flag": 0,
                    "insurer_name": "Star Health" if i % 4 == 1 else "New India Assurance",
                    "verified_billing_mode": "open_billing",
                }
            )
    return pd.DataFrame(rows)


def test_rule_and_ml_classifiers_on_synthetic_data(tmp_path: Path) -> None:
    catalog = load_csv_tariff_master(Path("data/templates/hospital_pricing_master_template.csv"))
    raw_df = _make_synthetic_df(80)
    feat_df = enrich_leakage_free_features(raw_df, catalog=catalog)
    y = feat_df["verified_billing_mode"].map(LABEL_TO_INT).to_numpy()

    rule_clf = RuleBasedBillingClassifier()
    rule_preds = rule_clf.predict(feat_df)
    assert (rule_preds == y).mean() >= 0.90

    for mtype in ("logistic_regression", "random_forest", "xgboost"):
        clf = TabularBillingClassifier(model_type=mtype)
        clf.fit(feat_df.iloc[:60], y[:60], calibrate=True)
        probs = clf.predict_proba(feat_df.iloc[60:])
        preds = (probs[:, 1] >= 0.5).astype(int)
        assert (preds == y[60:]).mean() >= 0.90
        exp = clf.explain_row(feat_df.iloc[60], probs[0])
        assert 0.5 <= exp.confidence <= 1.0
        assert len(exp.contributing_factors) > 0

    save_path = tmp_path / "xgb.joblib"
    clf.save(save_path)
    reloaded = TabularBillingClassifier.load(save_path)
    assert reloaded.predict_proba(feat_df.iloc[60:]).shape == (20, 2)
