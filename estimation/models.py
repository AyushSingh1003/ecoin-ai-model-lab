"""Hospital bill estimation models strictly separated by amount_type."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from classification.models import CATEGORICAL_COLS, NUMERIC_COLS, TEXT_COL
from pricing_engine.calculator import PricingCalculationResult, calculate_deterministic_bill
from pricing_engine.tariff_loader import TariffCatalog
from retrieval.case_retriever import HistoricalCaseRetriever, RetrievedCase


@dataclass
class BillEstimateOutput:
    """Structured hospital bill estimate output."""

    target_amount_type: Literal["initial_estimate", "preauthorisation_amount", "final_invoice"]
    predicted_amount_inr: float
    deterministic_amount_inr: Optional[float]
    retrieval_median_inr: Optional[float]
    pricing_status: str
    pricing_details: Optional[PricingCalculationResult] = None
    similar_cases: List[RetrievedCase] = field(default_factory=list)
    explanation: List[str] = field(default_factory=list)


def _build_regressor_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    text_pipe = TfidfVectorizer(max_features=200, ngram_range=(1, 2), min_df=1)
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_COLS),
            ("cat", cat_pipe, CATEGORICAL_COLS),
            ("txt", text_pipe, TEXT_COL),
        ],
        remainder="drop",
    )


class MLBillEstimator:
    """Regression / Tree / XGBoost estimator trained strictly on one verified `amount_type`."""

    def __init__(
        self,
        model_type: Literal["ridge", "random_forest", "xgboost"] = "xgboost",
        target_amount_type: Literal["initial_estimate", "preauthorisation_amount", "final_invoice"] = "final_invoice",
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.target_amount_type = target_amount_type
        self.random_state = random_state
        self.pipeline: Optional[Pipeline] = None
        self.fallback_median: float = 0.0

    def _make_estimator(self) -> Any:
        if self.model_type == "ridge":
            return Ridge(alpha=5.0)
        if self.model_type == "random_forest":
            return RandomForestRegressor(n_estimators=200, max_depth=8, random_state=self.random_state)
        return XGBRegressor(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=self.random_state,
        )

    def fit(self, df: pd.DataFrame, target_col: str = "verified_amount_inr") -> "MLBillEstimator":
        """Fit strictly on rows matching `self.target_amount_type` and positive target."""
        mask = pd.to_numeric(df[target_col], errors="coerce").fillna(0) > 0
        if "amount_type" in df.columns:
            mask = mask & (df["amount_type"].astype(str) == self.target_amount_type)
        train_sub = df.loc[mask].copy()
        if len(train_sub) == 0:
            raise ValueError(f"No positive training rows found for amount_type={self.target_amount_type}")

        y = pd.to_numeric(train_sub[target_col], errors="coerce").to_numpy(dtype=float)
        self.fallback_median = float(np.median(y))
        self.pipeline = Pipeline(
            steps=[
                ("prep", _build_regressor_preprocessor()),
                ("reg", self._make_estimator()),
            ]
        )
        # Train on log1p(INR) to handle right-skewed hospital bills cleanly
        self.pipeline.fit(train_sub, np.log1p(y))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Estimator has not been fitted.")
        log_preds = self.pipeline.predict(df)
        preds = np.expm1(np.clip(log_preds, 0.0, 16.0))
        return np.maximum(0.0, preds)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "MLBillEstimator":
        return joblib.load(path)


class HybridBillEstimator:
    """Combines deterministic rate-card math, ML estimation, and similar historical retrieval."""

    def __init__(
        self,
        ml_estimator: MLBillEstimator,
        retriever: HistoricalCaseRetriever,
        catalog: TariffCatalog,
        rules: Optional[Dict[str, object]] = None,
    ) -> None:
        self.ml_estimator = ml_estimator
        self.retriever = retriever
        self.catalog = catalog
        self.rules = rules

    def estimate_row(
        self,
        row: pd.Series,
        billing_mode: Literal["package_billing", "open_billing"] = "package_billing",
        top_k: int = 5,
    ) -> BillEstimateOutput:
        row_df = pd.DataFrame([row])
        ml_pred = float(self.ml_estimator.predict(row_df)[0])

        procs_raw = str(row.get("procedures_joined") or row.get("proposed_procedure") or "")
        procs = [p.strip() for p in procs_raw.split("|") if p.strip()]
        if not procs and str(row.get("proposed_procedure") or "").strip():
            procs = [str(row.get("proposed_procedure")).strip()]

        det = calculate_deterministic_bill(
            catalog=self.catalog,
            procedures=procs,
            room_category=str(row.get("ward_room") or "twin_sharing"),
            stay_days=float(row.get("stay_days_clean") or row.get("expected_stay_days") or 2.0),
            icu_days=float(row.get("icu_days_clean") or row.get("icu_days") or 0.0),
            insurer_name=str(row.get("insurer_name") or ""),
            tpa_name=str(row.get("tpa_name") or ""),
            billing_mode=billing_mode,
            rules=self.rules,
        )

        sim_cases = self.retriever.query(
            row,
            top_k=top_k,
            exclude_case_uid=str(row.get("case_uid") or ""),
            exclude_admission_id=str(row.get("admission_id_masked") or ""),
        )
        ret_amounts = [c.verified_amount_inr for c in sim_cases if c.verified_amount_inr]
        ret_median = float(np.median(ret_amounts)) if ret_amounts else None

        explanations: List[str] = []
        if det.pricing_status == "complete" and det.total_inr > 0:
            # Anchor heavily to deterministic rate-card calculation when all prices exist
            if ret_median is not None:
                final_pred = 0.65 * det.total_inr + 0.25 * ml_pred + 0.10 * ret_median
            else:
                final_pred = 0.75 * det.total_inr + 0.25 * ml_pred
            explanations.append(
                f"Deterministic tariff complete (INR {det.total_inr:,.0f}); anchored 65-75% to approved rate card."
            )
        elif ret_median is not None:
            final_pred = 0.65 * ml_pred + 0.35 * ret_median
            explanations.append(
                f"Deterministic pricing `{det.pricing_status}` ({len(det.missing_prices)} missing prices); "
                f"blended ML (INR {ml_pred:,.0f}) + historical retrieval median (INR {ret_median:,.0f})."
            )
        else:
            final_pred = ml_pred
            explanations.append(f"Used ML estimator (INR {ml_pred:,.0f}); deterministic pricing `{det.pricing_status}`.")

        return BillEstimateOutput(
            target_amount_type=self.ml_estimator.target_amount_type,
            predicted_amount_inr=round(final_pred, 2),
            deterministic_amount_inr=det.total_inr if det.total_inr > 0 else None,
            retrieval_median_inr=round(ret_median, 2) if ret_median is not None else None,
            pricing_status=det.pricing_status,
            pricing_details=det,
            similar_cases=sim_cases,
            explanation=explanations,
        )
