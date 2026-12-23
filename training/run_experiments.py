"""Train and evaluate baseline vs improved models with MLflow tracking and artifact versioning."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import numpy as np
import pandas as pd

from classification.models import LABEL_TO_INT, RuleBasedBillingClassifier, TabularBillingClassifier
from estimation.models import HybridBillEstimator, MLBillEstimator
from evaluation.error_analysis import analyze_classification_errors, analyze_estimation_errors
from evaluation.metrics import evaluate_bill_estimation, evaluate_classification
from features.case_features import enrich_leakage_free_features
from pricing_engine.tariff_loader import load_tariff_directory
from reports.exporter import export_evaluation_excel, write_management_summary
from retrieval.case_retriever import HistoricalCaseRetriever


def run_bill_estimation_experiment(
    cases_csv: Path,
    tariff_dir: Path,
    models_out_dir: Path,
    reports_out_dir: Path,
    mlflow_uri: str = "sqlite:///experiments/mlflow.db",
) -> Dict[str, Any]:
    """Train and evaluate baseline vs improved bill-estimation models on `cases_csv`."""
    raw_df = pd.read_csv(cases_csv)
    catalog = load_tariff_directory(tariff_dir, fallback_csv=Path("data/templates/hospital_pricing_master_template.csv"))
    df = enrich_leakage_free_features(raw_df, catalog=catalog)

    # Filter strictly to verified final_invoice records with positive amounts
    est_df = df[
        (df["amount_type"].astype(str) == "final_invoice")
        & (pd.to_numeric(df["verified_amount_inr"], errors="coerce").fillna(0) > 0)
    ].copy()

    train_df = est_df[est_df["split"] == "train"].copy()
    test_df = est_df[est_df["split"] == "test"].copy()
    if len(test_df) == 0:
        test_df = est_df[est_df["split"] == "val"].copy()

    y_train = pd.to_numeric(train_df["verified_amount_inr"]).to_numpy(dtype=float)
    y_test = pd.to_numeric(test_df["verified_amount_inr"]).to_numpy(dtype=float)

    # 1. Baseline A: Global Train Median
    global_median = float(np.median(y_train))
    preds_median = np.full(len(test_df), global_median, dtype=float)

    # 2. Baseline B: Leakage-free Historical Case Retrieval Median
    retriever = HistoricalCaseRetriever().fit(train_df)
    preds_retrieval = []
    for _, row in test_df.iterrows():
        matches = retriever.query(
            row,
            top_k=5,
            exclude_case_uid=str(row.get("case_uid") or ""),
            exclude_admission_id=str(row.get("admission_id_masked") or ""),
        )
        vals = [m.verified_amount_inr for m in matches if m.verified_amount_inr]
        preds_retrieval.append(float(np.median(vals)) if vals else global_median)
    preds_retrieval_arr = np.asarray(preds_retrieval, dtype=float)

    # 3. Linear Ridge Regression
    ridge_est = MLBillEstimator(model_type="ridge", target_amount_type="final_invoice").fit(train_df)
    preds_ridge = ridge_est.predict(test_df)

    # 4. Random Forest Regressor
    rf_est = MLBillEstimator(model_type="random_forest", target_amount_type="final_invoice").fit(train_df)
    preds_rf = rf_est.predict(test_df)

    # 5. XGBoost Regressor
    xgb_est = MLBillEstimator(model_type="xgboost", target_amount_type="final_invoice").fit(train_df)
    preds_xgb = xgb_est.predict(test_df)

    # 6. Hybrid (Deterministic Tariff + XGBoost + Retrieval)
    hybrid = HybridBillEstimator(xgb_est, retriever, catalog)
    preds_hybrid = np.asarray(
        [hybrid.estimate_row(row, billing_mode="open_billing").predicted_amount_inr for _, row in test_df.iterrows()],
        dtype=float,
    )

    est_metrics: Dict[str, Dict[str, Any]] = {
        "baseline_train_median": evaluate_bill_estimation(y_test, preds_median),
        "baseline_historical_retrieval": evaluate_bill_estimation(y_test, preds_retrieval_arr),
        "ridge_regression": evaluate_bill_estimation(y_test, preds_ridge),
        "random_forest": evaluate_bill_estimation(y_test, preds_rf),
        "xgboost_regressor": evaluate_bill_estimation(y_test, preds_xgb),
        "hybrid_tariff_xgb_retrieval": evaluate_bill_estimation(y_test, preds_hybrid),
    }

    best_model_name = min(est_metrics.keys(), key=lambda k: est_metrics[k]["mae_inr"])
    best_preds_map = {
        "baseline_train_median": preds_median,
        "baseline_historical_retrieval": preds_retrieval_arr,
        "ridge_regression": preds_ridge,
        "random_forest": preds_rf,
        "xgboost_regressor": preds_xgb,
        "hybrid_tariff_xgb_retrieval": preds_hybrid,
    }

    eval_table = test_df[
        [
            "case_uid",
            "insurer_name",
            "ward_room",
            "proposed_procedure",
            "stay_days_clean",
            "missing_field_count",
            "tariff_match_score",
            "verified_amount_inr",
        ]
    ].copy()
    eval_table["pred_baseline_median"] = np.round(preds_median, 2)
    eval_table["pred_retrieval"] = np.round(preds_retrieval_arr, 2)
    eval_table["pred_ridge"] = np.round(preds_ridge, 2)
    eval_table["pred_rf"] = np.round(preds_rf, 2)
    eval_table["pred_xgb"] = np.round(preds_xgb, 2)
    eval_table["pred_hybrid"] = np.round(preds_hybrid, 2)
    eval_table["predicted_amount_inr"] = eval_table["pred_xgb"] if best_model_name == "xgboost_regressor" else np.round(best_preds_map[best_model_name], 2)

    error_summary = analyze_estimation_errors(eval_table, actual_col="verified_amount_inr", pred_col="predicted_amount_inr")

    # Classification evaluation ONLY if verified_billing_mode labels exist
    cls_metrics: Dict[str, Dict[str, Any]] = {}
    labeled_df = df[df["verified_billing_mode"].isin(["package_billing", "open_billing"])].copy()
    if len(labeled_df) >= 20 and labeled_df["verified_billing_mode"].nunique() == 2:
        c_train = labeled_df[labeled_df["split"] == "train"]
        c_test = labeled_df[labeled_df["split"] == "test"]
        if len(c_train) >= 10 and len(c_test) >= 5 and c_train["verified_billing_mode"].nunique() == 2:
            yc_train = c_train["verified_billing_mode"].map(LABEL_TO_INT).to_numpy()
            yc_test = c_test["verified_billing_mode"].map(LABEL_TO_INT).to_numpy()
            rule = RuleBasedBillingClassifier()
            rule_p = rule.predict_proba(c_test)[:, 1]
            cls_metrics["rule_baseline"] = {
                **evaluate_classification(yc_test, (rule_p >= 0.5).astype(int), rule_p),
                "label_source": "verified_billing_mode",
            }
            for mtype in ("logistic_regression", "random_forest", "xgboost"):
                clf = TabularBillingClassifier(model_type=mtype).fit(c_train, yc_train)
                probs = clf.predict_proba(c_test)[:, 1]
                cls_metrics[mtype] = {
                    **evaluate_classification(yc_test, (probs >= 0.5).astype(int), probs),
                    "label_source": "verified_billing_mode",
                }
                clf.save(models_out_dir / f"classifier_{mtype}.joblib")

    # Save versioned artifacts
    version_tag = datetime.now(timezone.utc).strftime("v_%Y%m%d_%H%M%S")
    models_out_dir.mkdir(parents=True, exist_ok=True)
    ridge_est.save(models_out_dir / "bill_ridge.joblib")
    rf_est.save(models_out_dir / "bill_random_forest.joblib")
    xgb_est.save(models_out_dir / "bill_xgboost.joblib")

    metadata = {
        "model_version": version_tag,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_csv": str(cases_csv),
        "n_total_positive_final_invoice": int(len(est_df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "best_estimation_model": best_model_name,
        "estimation_metrics": est_metrics,
        "classification_metrics": cls_metrics,
        "error_summary": error_summary,
    }
    (models_out_dir / "latest_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Log to MLflow
    Path("experiments").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("ecoin_bill_estimation")
    for mname, mvals in est_metrics.items():
        with mlflow.start_run(run_name=f"{version_tag}_{mname}"):
            mlflow.log_param("model_name", mname)
            mlflow.log_param("n_train", len(train_df))
            mlflow.log_param("n_test", len(test_df))
            for k, v in mvals.items():
                if isinstance(v, (int, float)) and v is not None:
                    mlflow.log_metric(k, float(v))

    # Export Excel & Management Summary
    reports_out_dir.mkdir(parents=True, exist_ok=True)
    export_evaluation_excel(
        reports_out_dir / "ecoin_evaluation_report.xlsx",
        eval_table,
        cls_metrics,
        est_metrics,
        error_summary,
    )
    write_management_summary(
        reports_out_dir / "management_summary.md",
        dataset_info={
            "Model Version": version_tag,
            "Source Dataset": str(cases_csv),
            "Total Positive Final-Invoice Cases": len(est_df),
            "Train / Test Split (Patient/Case Level)": f"{len(train_df)} train / {len(test_df)} test",
            "Best Estimation Model (Lowest MAE)": best_model_name,
        },
        classification_metrics=cls_metrics,
        estimation_metrics=est_metrics,
        error_summary=error_summary,
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ECOIN ML training & evaluation experiments.")
    parser.add_argument("--cases-csv", type=Path, default=Path("data/processed/cases_local.csv"))
    parser.add_argument("--tariff-dir", type=Path, default=Path("data/raw/tariffs"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/artifacts"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    meta = run_bill_estimation_experiment(
        cases_csv=args.cases_csv,
        tariff_dir=args.tariff_dir,
        models_out_dir=args.models_dir,
        reports_out_dir=args.reports_dir,
    )
    print(json.dumps(meta["estimation_metrics"], indent=2))
    print("Best model:", meta["best_estimation_model"])


if __name__ == "__main__":
    main()
