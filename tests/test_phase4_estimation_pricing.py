"""Synthetic unit tests for Phase 4 deterministic pricing, retrieval, and bill estimation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from estimation.models import HybridBillEstimator, MLBillEstimator
from features.case_features import enrich_leakage_free_features
from pricing_engine.calculator import calculate_deterministic_bill
from pricing_engine.tariff_loader import load_csv_tariff_master
from retrieval.case_retriever import HistoricalCaseRetriever


def _make_estimation_df(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n):
        stay = float(rng.integers(1, 6))
        icu = float(rng.integers(0, 2))
        base = 75000.0 + stay * 6000.0 + icu * 15000.0 + float(rng.normal(0, 2500))
        rows.append(
            {
                "case_uid": f"EST_{i}",
                "admission_id_masked": f"ADM_{i}",
                "diagnosis": "Cholelithiasis" if i % 2 == 0 else "Inguinal Hernia",
                "proposed_procedure": "Laparoscopic Cholecystectomy",
                "treatment_plan": "surgical",
                "approach": "laparoscopic",
                "ward_room": "twin_sharing",
                "expected_stay_days": stay,
                "icu_days": icu,
                "num_comorbidities": int(icu),
                "insurer_name": "Standard",
                "amount_type": "final_invoice",
                "verified_amount_inr": round(max(30000.0, base), 2),
            }
        )
    return pd.DataFrame(rows)


def test_deterministic_pricing_never_invents_missing_prices() -> None:
    cat = load_csv_tariff_master(Path("data/templates/hospital_pricing_master_template.csv"))
    ok_res = calculate_deterministic_bill(
        cat,
        procedures=["Laparoscopic Cholecystectomy"],
        room_category="twin_sharing",
        billing_mode="package_billing",
    )
    assert ok_res.total_inr == 75000.0
    assert ok_res.pricing_status == "template_incomplete"
    assert ok_res.missing_prices == []

    missing_res = calculate_deterministic_bill(
        cat,
        procedures=["Unlisted Experimental Robotic Procedure XYZ"],
        room_category="twin_sharing",
        billing_mode="package_billing",
    )
    assert missing_res.total_inr == 0.0
    assert len(missing_res.missing_prices) >= 1


def test_amount_type_separation_prevents_mixing() -> None:
    df = enrich_leakage_free_features(_make_estimation_df(20))
    df["amount_type"] = "initial_estimate"
    est = MLBillEstimator(model_type="ridge", target_amount_type="final_invoice")
    with pytest.raises(ValueError, match="amount_type=final_invoice"):
        est.fit(df)


def test_hybrid_estimator_and_leakage_free_retrieval() -> None:
    cat = load_csv_tariff_master(Path("data/templates/hospital_pricing_master_template.csv"))
    df = enrich_leakage_free_features(_make_estimation_df(60), catalog=cat)
    train_df = df.iloc[:45]
    test_df = df.iloc[45:]

    est = MLBillEstimator(model_type="xgboost", target_amount_type="final_invoice").fit(train_df)
    preds = est.predict(test_df)
    assert len(preds) == 15
    assert np.all(preds > 0)

    retriever = HistoricalCaseRetriever().fit(train_df)
    # Query with a train UID to verify self-exclusion
    self_uid = str(train_df.iloc[0]["case_uid"])
    matches = retriever.query(train_df.iloc[0], top_k=5, exclude_case_uid=self_uid)
    assert all(m.case_uid != self_uid for m in matches)

    hybrid = HybridBillEstimator(est, retriever, cat)
    out = hybrid.estimate_row(test_df.iloc[0], billing_mode="package_billing")
    assert out.predicted_amount_inr > 0
    assert out.deterministic_amount_inr == 75000.0
    assert len(out.similar_cases) > 0
