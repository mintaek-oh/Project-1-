from __future__ import annotations

import numpy as np


def make_time_bins(start: float, stop: float, bin_size_s: float) -> np.ndarray:
    num_bins = int(np.floor((stop - start) / bin_size_s))
    edges = start + np.arange(num_bins + 1) * bin_size_s
    return edges


def bin_spikes(spike_times: list[np.ndarray], bin_edges: np.ndarray) -> np.ndarray:
    counts = np.zeros((len(bin_edges) - 1, len(spike_times)), dtype=np.float32)
    for idx, times in enumerate(spike_times):
        counts[:, idx], _ = np.histogram(times, bins=bin_edges)
    return counts


def bin_kinematics(position: np.ndarray, position_times: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    binned = np.zeros((len(bin_edges) - 1, position.shape[1]), dtype=np.float32)
    for i in range(len(bin_edges) - 1):
        start, stop = bin_edges[i], bin_edges[i + 1]
        mask = (position_times >= start) & (position_times < stop)
        if not np.any(mask):
            binned[i] = binned[i - 1] if i > 0 else 0.0
        else:
            binned[i] = position[mask].mean(axis=0)
    return binned


def with_history(features: np.ndarray, history_bins: int) -> np.ndarray:
    if history_bins <= 1:
        return features
    num_bins, num_features = features.shape
    stacked = np.zeros((num_bins - history_bins + 1, num_features * history_bins), dtype=np.float32)
    for idx in range(history_bins):
        stacked[:, idx * num_features : (idx + 1) * num_features] = features[idx : idx + stacked.shape[0]]
    return stacked


def align_history(features: np.ndarray, targets: np.ndarray, history_bins: int) -> tuple[np.ndarray, np.ndarray]:
    if history_bins <= 1:
        return features, targets
    trimmed_targets = targets[history_bins - 1 :]
    return features, trimmed_targets


def zscore(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std == 0] = 1.0
    return (train - mean) / std, (test - mean) / std, mean, std
