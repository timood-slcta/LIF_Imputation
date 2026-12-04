"""Scores computed on masked trees only."""

from __future__ import annotations

import numpy as np


def score(truth: np.ndarray, prediction: np.ndarray, masked: np.ndarray) -> dict:
    """MAE, RMSE, relative total error (%) and cumulated absolute error."""
    valid = masked & np.isfinite(truth) & np.isfinite(prediction)
    if not valid.any():
        raise ValueError("No masked tree with a finite prediction")
    yt, yp = truth[valid], prediction[valid]
    total = float(yt.sum())
    return {
        "n": int(valid.sum()),
        "n_unpredicted": int((masked & np.isfinite(truth) & ~np.isfinite(prediction)).sum()),
        "MAE": float(np.mean(np.abs(yt - yp))),
        "RMSE": float(np.sqrt(np.mean((yt - yp) ** 2))),
        "RTE_pct": float((yp.sum() - total) / total * 100) if total else np.nan,
        "CAE": float(np.sum(np.abs(yt - yp))),
    }
