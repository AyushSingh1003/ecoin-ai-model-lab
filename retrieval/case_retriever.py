"""Similar historical case retrieval with strict train-only leakage prevention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RetrievedCase:
    """Similar historical case with explanation of similarity factors."""

    case_uid: str
    similarity_score: float
    verified_amount_inr: Optional[float]
    ward_room: str
    insurer_name: str
    diagnosis: str
    proposed_procedure: str
    reasons: List[str]


class HistoricalCaseRetriever:
    """Retrieves top-k similar historical cases without leaking evaluation targets."""

    def __init__(self) -> None:
        self.index_df: Optional[pd.DataFrame] = None
        self.vectorizer = TfidfVectorizer(max_features=300, ngram_range=(1, 2), min_df=1)
        self.tfidf_matrix: Optional[np.ndarray] = None

    def fit(self, train_df: pd.DataFrame) -> "HistoricalCaseRetriever":
        """Index ONLY historical training cases that have valid positive amounts."""
        valid = train_df[
            pd.to_numeric(train_df.get("verified_amount_inr"), errors="coerce").fillna(0) > 0
        ].copy()
        valid = valid.reset_index(drop=True)
        self.index_df = valid
        texts = valid.get("clinical_text", pd.Series([""] * len(valid))).fillna("").astype(str).tolist()
        if texts:
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        else:
            self.tfidf_matrix = None
        return self

    def query(
        self,
        row: pd.Series,
        top_k: int = 5,
        exclude_case_uid: Optional[str] = None,
        exclude_admission_id: Optional[str] = None,
    ) -> List[RetrievedCase]:
        """Find top-k similar historical cases, strictly excluding self/same-admission cases."""
        if self.index_df is None or len(self.index_df) == 0:
            return []

        q_text = str(row.get("clinical_text") or f"{row.get('diagnosis', '')} {row.get('proposed_procedure', '')}").strip()
        if self.tfidf_matrix is not None and q_text:
            q_vec = self.vectorizer.transform([q_text])
            text_sims = cosine_similarity(q_vec, self.tfidf_matrix).ravel()
        else:
            text_sims = np.zeros(len(self.index_df), dtype=float)

        q_room = str(row.get("ward_room") or "unknown")
        q_ins = str(row.get("insurer_name") or "").lower().strip()
        q_stay = float(row.get("stay_days_clean") or row.get("expected_stay_days") or 2.0)

        results: List[RetrievedCase] = []
        for idx, cand in self.index_df.iterrows():
            c_uid = str(cand.get("case_uid", ""))
            c_adm = str(cand.get("admission_id_masked", ""))
            if exclude_case_uid and c_uid == exclude_case_uid:
                continue
            if exclude_admission_id and c_adm and c_adm == exclude_admission_id:
                continue

            score = 0.60 * float(text_sims[idx])
            reasons: List[str] = []
            if text_sims[idx] > 0.15:
                reasons.append(f"Clinical/procedure similarity={text_sims[idx]:.2f}")

            c_room = str(cand.get("ward_room") or "unknown")
            if q_room != "unknown" and c_room == q_room:
                score += 0.15
                reasons.append(f"Same room category ({q_room})")

            c_ins = str(cand.get("insurer_name") or "").lower().strip()
            if q_ins and c_ins and (q_ins in c_ins or c_ins in q_ins):
                score += 0.15
                reasons.append(f"Same insurer ({cand.get('insurer_name')})")

            c_stay = float(cand.get("stay_days_clean") or cand.get("expected_stay_days") or 2.0)
            stay_sim = max(0.0, 1.0 - abs(q_stay - c_stay) / max(3.0, q_stay, c_stay))
            score += 0.10 * stay_sim
            if abs(q_stay - c_stay) <= 1.0:
                reasons.append(f"Similar stay ({c_stay:.0f}d)")

            if not reasons:
                reasons.append("Fallback nearest historical stay/case profile")

            results.append(
                RetrievedCase(
                    case_uid=c_uid,
                    similarity_score=round(score, 4),
                    verified_amount_inr=float(cand["verified_amount_inr"]),
                    ward_room=c_room,
                    insurer_name=str(cand.get("insurer_name") or ""),
                    diagnosis=str(cand.get("diagnosis") or ""),
                    proposed_procedure=str(cand.get("proposed_procedure") or ""),
                    reasons=reasons,
                )
            )

        results.sort(key=lambda r: r.similarity_score, reverse=True)
        return results[:top_k]
