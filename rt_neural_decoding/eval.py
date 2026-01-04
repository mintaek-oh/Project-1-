from __future__ import annotations

import numpy as np


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    if y_pred.ndim == 1:
        y_pred = y_pred[:, None]
    correlations = []
    for dim in range(y_true.shape[1]):
        true = y_true[:, dim]
        pred = y_pred[:, dim]
        if np.std(true) == 0 or np.std(pred) == 0:
            correlations.append(0.0)
        else:
            correlations.append(np.corrcoef(true, pred)[0, 1])
    return float(np.mean(correlations))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
