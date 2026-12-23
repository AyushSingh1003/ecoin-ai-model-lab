"""Classification and bill-estimation evaluation metrics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    root_mean_squared_error,
)

from classification.models import LABELS


def expected_calibration_error(y_true: np.ndarray, y_prob_pos: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins."""
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            mask = (y_prob_pos >= lo) & (y_prob_pos <= hi)
        else:
            mask = (y_prob_pos >= lo) & (y_prob_pos < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_conf = float(np.mean(y_prob_pos[mask]))
        avg_acc = float(np.mean(y_true[mask]))
        ece += (cnt / n) * abs(avg_acc - avg_conf)
    return round(float(ece), 4)


def evaluate_classification(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob_pos: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Compute full classification, per-class, confusion matrix, and calibration metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if len(yt) == 0:
        return {"n_samples": 0}

    cm = confusion_matrix(yt, yp, labels=[0, 1]).tolist()
    per_class = classification_report(
        yt,
        yp,
        labels=[0, 1],
        target_names=list(LABELS),
        output_dict=True,
        zero_division=0,
    )

    out: Dict[str, Any] = {
        "n_samples": int(len(yt)),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "precision_macro": round(float(precision_score(yt, yp, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(yt, yp, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(yt, yp, average="weighted", zero_division=0)), 4),
        "confusion_matrix": cm,
        "per_class": {
            lbl: {
                "precision": round(float(per_class[lbl]["precision"]), 4),
                "recall": round(float(per_class[lbl]["recall"]), 4),
                "f1_score": round(float(per_class[lbl]["f1-score"]), 4),
                "support": int(per_class[lbl]["support"]),
            }
            for lbl in LABELS
        },
    }
    if y_prob_pos is not None:
        probs = np.clip(np.asarray(y_prob_pos, dtype=float), 0.0, 1.0)
        out["brier_score"] = round(float(brier_score_loss(yt, probs)), 4)
        out["ece"] = expected_calibration_error(yt, probs)
    return out


def evaluate_bill_estimation(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    tolerances_pct: Sequence[int] = (5, 10, 20),
) -> Dict[str, Any]:
    """Compute regression, percentage tolerance, and over/under-estimation metrics."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    valid_mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[valid_mask]
    yp = yp[valid_mask]
    if len(yt) == 0:
        return {"n_samples": 0}

    errors = yp - yt
    abs_errors = np.abs(errors)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))

    # MAPE is mathematically defined only when every actual value > 0
    all_positive = bool(np.all(yt > 0))
    if all_positive:
        ape = abs_errors / yt
        mape: Optional[float] = round(float(np.mean(ape) * 100.0), 2)
        mdape: Optional[float] = round(float(np.median(ape) * 100.0), 2)
        within_pct = {
            f"within_{t}pct": round(float(np.mean(ape <= (t / 100.0)) * 100.0), 2)
            for t in tolerances_pct
        }
    else:
        pos_mask = yt > 0
        mape = None
        mdape = round(float(np.median(abs_errors[pos_mask] / yt[pos_mask]) * 100.0), 2) if np.any(pos_mask) else None
        within_pct = {
            f"within_{t}pct": round(
                float(np.mean((abs_errors[pos_mask] / yt[pos_mask]) <= (t / 100.0)) * 100.0), 2
            )
            if np.any(pos_mask)
            else 0.0
            for t in tolerances_pct
        }

    over_mask = errors > 0
    under_mask = errors < 0

    return {
        "n_samples": int(len(yt)),
        "mae_inr": round(mae, 2),
        "rmse_inr": round(rmse, 2),
        "mape_pct": mape,
        "mape_note": None if all_positive else "MAPE omitted because actual amounts include <= 0 values",
        "median_ape_pct": mdape,
        **within_pct,
        "overestimation_rate_pct": round(float(np.mean(over_mask) * 100.0), 2),
        "underestimation_rate_pct": round(float(np.mean(under_mask) * 100.0), 2),
        "mean_bias_inr": round(float(np.mean(errors)), 2),
        "median_signed_error_inr": round(float(np.median(errors)), 2),
        "mean_overestimation_inr": round(float(np.mean(errors[over_mask])), 2) if np.any(over_mask) else 0.0,
        "mean_underestimation_inr": round(float(np.mean(errors[under_mask])), 2) if np.any(under_mask) else 0.0,
    }
