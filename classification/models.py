"""Package Billing vs Open Bill classifiers with confidence calibration & explanations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

LABELS = ("package_billing", "open_billing")
LABEL_TO_INT = {"package_billing": 0, "open_billing": 1}
INT_TO_LABEL = {0: "package_billing", 1: "open_billing"}

CATEGORICAL_COLS = ["ward_room", "approach", "treatment_plan", "resolved_price_slug"]
NUMERIC_COLS = [
    "stay_days_clean",
    "icu_days_clean",
    "num_procedures_clean",
    "num_comorbidities_clean",
    "complication_flag",
    "redo_surgery_flag",
    "emergency_flag",
    "is_star_health",
    "tariff_match_score",
    "has_tariff_package_match",
    "matched_tariff_pkg_rate",
]
TEXT_COL = "clinical_text"


@dataclass
class ClassificationPrediction:
    """Single-case prediction output with confidence, explanations, and review trigger."""

    predicted_mode: Literal["package_billing", "open_billing"]
    confidence: float
    probabilities: Dict[str, float]
    contributing_factors: List[str] = field(default_factory=list)
    needs_human_review: bool = False
    review_reasons: List[str] = field(default_factory=list)


class RuleBasedBillingClassifier:
    """Deterministic ECOIN business-rule baseline for Package vs Open Bill."""

    def __init__(self, review_threshold: float = 0.70, package_match_threshold: float = 0.45) -> None:
        self.review_threshold = review_threshold
        self.package_match_threshold = package_match_threshold
        self.name = "rule_baseline"

    def predict_row(self, row: pd.Series) -> ClassificationPrediction:
        reasons: List[str] = []
        review_reasons: List[str] = []

        if int(row.get("is_star_health", 0)) == 1:
            reasons.append("Insurer matches Star Health (configured open-billing tariff)")
            p_open = 0.95
        elif int(row.get("complication_flag", 0)) == 1 or float(row.get("icu_days_clean", 0.0)) > 0:
            reasons.append("Critical/ICU or complication documented -> Open/Grade billing")
            p_open = 0.85
        elif int(row.get("redo_surgery_flag", 0)) == 1 or int(row.get("num_comorbidities_clean", 0)) >= 2:
            reasons.append("Redo surgery or multiple comorbidities -> complex open/grade path")
            p_open = 0.78
        elif int(row.get("has_tariff_package_match", 0)) == 1:
            score = float(row.get("tariff_match_score", 0.0))
            reasons.append(f"Matched hospital tariff package (similarity={score:.2f})")
            p_open = max(0.08, 0.35 - 0.25 * score)
        else:
            reasons.append("No matching hospital PPN package found -> fallback to open/grade billing")
            p_open = 0.65
            review_reasons.append("Uncertain tariff match; verify against hospital rate card")

        if not str(row.get("clinical_text", "")).strip():
            review_reasons.append("Missing diagnosis/procedure clinical text")
        if str(row.get("ward_room", "unknown")) == "unknown":
            review_reasons.append("Missing room category")

        p_pkg = round(1.0 - p_open, 4)
        p_open = round(p_open, 4)
        pred: Literal["package_billing", "open_billing"] = "open_billing" if p_open >= 0.5 else "package_billing"
        conf = max(p_pkg, p_open)
        if conf < self.review_threshold:
            review_reasons.append(f"Low confidence ({conf:.2f} < {self.review_threshold:.2f})")

        return ClassificationPrediction(
            predicted_mode=pred,
            confidence=conf,
            probabilities={"package_billing": p_pkg, "open_billing": p_open},
            contributing_factors=reasons,
            needs_human_review=bool(review_reasons),
            review_reasons=review_reasons,
        )

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        probs = []
        for _, row in df.iterrows():
            res = self.predict_row(row)
            probs.append([res.probabilities["package_billing"], res.probabilities["open_billing"]])
        return np.asarray(probs, dtype=float)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(df)
        return np.where(probs[:, 1] >= 0.5, 1, 0)


def build_feature_preprocessor() -> ColumnTransformer:
    """Create unified ColumnTransformer for tabular + clinical text features."""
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


class TabularBillingClassifier:
    """Wrapper around sklearn/XGBoost pipelines with calibration & factor explanations."""

    def __init__(
        self,
        model_type: Literal["logistic_regression", "random_forest", "xgboost"] = "xgboost",
        review_threshold: float = 0.70,
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.review_threshold = review_threshold
        self.random_state = random_state
        self.pipeline: Optional[Any] = None

    def _make_base_estimator(self) -> Any:
        if self.model_type == "logistic_regression":
            return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=self.random_state)
        if self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                class_weight="balanced",
                random_state=self.random_state,
            )
        return XGBClassifier(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=self.random_state,
        )

    def fit(self, df: pd.DataFrame, y: Sequence[int], calibrate: bool = True) -> "TabularBillingClassifier":
        y_arr = np.asarray(y, dtype=int)
        base_pipe = Pipeline(
            steps=[
                ("prep", build_feature_preprocessor()),
                ("clf", self._make_base_estimator()),
            ]
        )
        min_class_count = int(min(np.sum(y_arr == 0), np.sum(y_arr == 1))) if len(y_arr) else 0
        if calibrate and min_class_count >= 6:
            cv_folds = min(3, min_class_count // 2)
            self.pipeline = CalibratedClassifierCV(base_pipe, method="sigmoid", cv=cv_folds)
            self.pipeline.fit(df, y_arr)
        else:
            self.pipeline = base_pipe
            self.pipeline.fit(df, y_arr)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Model has not been fitted.")
        return self.pipeline.predict_proba(df)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(df)
        return np.where(probs[:, 1] >= 0.5, 1, 0)

    def explain_row(self, row: pd.Series, probs_row: np.ndarray) -> ClassificationPrediction:
        p_pkg = round(float(probs_row[0]), 4)
        p_open = round(float(probs_row[1]), 4)
        pred: Literal["package_billing", "open_billing"] = "open_billing" if p_open >= 0.5 else "package_billing"
        conf = max(p_pkg, p_open)

        factors: List[str] = []
        if int(row.get("is_star_health", 0)) == 1:
            factors.append("Star Health policy favors open billing")
        if int(row.get("has_tariff_package_match", 0)) == 1:
            factors.append(f"Tariff package match score={float(row.get('tariff_match_score', 0.0)):.2f}")
        else:
            factors.append("No strong tariff package match found")
        if int(row.get("complication_flag", 0)) == 1 or float(row.get("icu_days_clean", 0.0)) > 0:
            factors.append("Complication or ICU days present")
        if int(row.get("num_comorbidities_clean", 0)) > 0:
            factors.append(f"Comorbidities count={int(row.get('num_comorbidities_clean', 0))}")
        factors.append(f"Expected stay={float(row.get('stay_days_clean', 0.0)):.1f}d, room={row.get('ward_room', 'unknown')}")

        review_reasons: List[str] = []
        if conf < self.review_threshold:
            review_reasons.append(f"Confidence {conf:.2f} below threshold {self.review_threshold:.2f}")
        if not str(row.get("clinical_text", "")).strip():
            review_reasons.append("Missing clinical procedure/diagnosis details")
        if str(row.get("ward_room", "unknown")) == "unknown":
            review_reasons.append("Missing room category")

        return ClassificationPrediction(
            predicted_mode=pred,
            confidence=conf,
            probabilities={"package_billing": p_pkg, "open_billing": p_open},
            contributing_factors=factors,
            needs_human_review=bool(review_reasons),
            review_reasons=review_reasons,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "TabularBillingClassifier":
        return joblib.load(path)
