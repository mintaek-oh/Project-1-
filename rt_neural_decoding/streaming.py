from __future__ import annotations

import numpy as np


def simulate_streaming(
    features: np.ndarray,
    targets: np.ndarray,
    latency_bins: int,
    update_bins: int,
    predictor,
) -> tuple[np.ndarray, np.ndarray]:
    if latency_bins < 0:
        raise ValueError("Latency bins must be >= 0")
    predictions = []
    indices = []
    for idx in range(latency_bins, len(features), update_bins):
        feature_idx = idx - latency_bins
        if feature_idx < 0:
            continue
        window = features[feature_idx]
        window = window.reshape(1, window.shape[0], window.shape[1])
        pred = predictor(window)
        predictions.append(pred)
        indices.append(idx)
    if not predictions:
        return np.empty((0, targets.shape[1])), np.empty((0, targets.shape[1]))
    stacked = np.vstack(predictions)
    aligned = np.vstack([targets[i] for i in indices])
    return stacked, aligned
