from __future__ import annotations

import argparse
import pathlib
from dataclasses import dataclass

import numpy as np
import torch
import yaml

from rt_neural_decoding.data.download import DandiConfig, ensure_nwb
from rt_neural_decoding.data.loader import load_nwb
from rt_neural_decoding.eval import pearson_r, r2_score, rmse
from rt_neural_decoding.features import (
    align_history,
    bin_kinematics,
    bin_spikes,
    make_time_bins,
    with_history,
    zscore,
)
from rt_neural_decoding.models.baseline import RidgeDecoder
from rt_neural_decoding.models.nn import GRUTrainer
from rt_neural_decoding.report import write_report
from rt_neural_decoding.streaming import simulate_streaming


@dataclass
class Dataset:
    features: np.ndarray
    targets: np.ndarray


def load_config(path: pathlib.Path) -> dict:
    return yaml.safe_load(path.read_text())


def build_dataset(paths: list[pathlib.Path], bin_ms: int, history_bins: int) -> Dataset:
    if not paths:
        raise ValueError("No NWB files available. Provide a path or enable DANDI download.")
    datasets = []
    for path in paths:
        data = load_nwb(path)
        start = max(0.0, data.position_times.min())
        stop = min(data.position_times.max(), max(times.max() for times in data.spike_times))
        bin_edges = make_time_bins(start, stop, bin_ms / 1000.0)
        spikes = bin_spikes(data.spike_times, bin_edges)
        kinematics = bin_kinematics(data.position, data.position_times, bin_edges)
        datasets.append((spikes, kinematics))
    features = np.concatenate([item[0] for item in datasets], axis=0)
    targets = np.concatenate([item[1] for item in datasets], axis=0)
    features = with_history(features, history_bins)
    features, targets = align_history(features, targets, history_bins)
    return Dataset(features=features, targets=targets)


def train_test_split(dataset: Dataset, train_fraction: float) -> tuple[Dataset, Dataset]:
    split = int(len(dataset.features) * train_fraction)
    train = Dataset(features=dataset.features[:split], targets=dataset.targets[:split])
    test = Dataset(features=dataset.features[split:], targets=dataset.targets[split:])
    return train, test


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=pathlib.Path, default=pathlib.Path("rt_neural_decoding/configs/default.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    raw_dir = pathlib.Path(config["data"]["raw_dir"])
    dandi_cfg = config["data"].get("dandi")
    dandi = None
    if dandi_cfg:
        dandi = DandiConfig(
            dandiset_id=str(dandi_cfg.get("dandiset_id", "")),
            asset_path=str(dandi_cfg.get("asset_path", "")),
            version=str(dandi_cfg.get("version", "draft")),
        )
    nwb_paths = config["data"].get("nwb_paths", [])
    paths = ensure_nwb(raw_dir, dandi, nwb_paths)
    if not paths and config["data"].get("use_synthetic_if_missing", False):
        np.random.seed(0)
        synthetic_features = np.random.poisson(0.2, size=(2000, 32)).astype(np.float32)
        synthetic_targets = np.random.randn(2000, 2).astype(np.float32)
        dataset = Dataset(features=with_history(synthetic_features, config["preprocessing"]["history_bins"]), targets=synthetic_targets)
        dataset.features, dataset.targets = align_history(dataset.features, dataset.targets, config["preprocessing"]["history_bins"])
    else:
        dataset = build_dataset(paths, config["preprocessing"]["bin_ms"], config["preprocessing"]["history_bins"])

    train, test = train_test_split(dataset, config["split"]["train_fraction"])
    if config["preprocessing"].get("zscore", True):
        train_features, test_features, _, _ = zscore(train.features, test.features)
    else:
        train_features, test_features = train.features, test.features

    baseline = RidgeDecoder(alpha=config["models"]["ridge_alpha"])
    baseline.fit(train_features, train.targets)
    baseline_preds = baseline.predict(test_features)

    baseline_metrics = {
        "r2": r2_score(test.targets, baseline_preds),
        "pearson_r": pearson_r(test.targets, baseline_preds),
        "rmse": rmse(test.targets, baseline_preds),
    }

    history_bins = config["preprocessing"]["history_bins"]
    sequence_train = train_features.reshape(-1, history_bins, train_features.shape[1] // history_bins)
    sequence_test = test_features.reshape(-1, history_bins, test_features.shape[1] // history_bins)

    trainer = GRUTrainer(
        hidden_size=config["models"]["nn"]["hidden_size"],
        num_layers=config["models"]["nn"]["num_layers"],
        dropout=config["models"]["nn"]["dropout"],
        lr=config["models"]["nn"]["lr"],
        epochs=config["models"]["nn"]["epochs"],
        batch_size=config["models"]["nn"]["batch_size"],
    )
    torch.manual_seed(0)
    model = trainer.fit(sequence_train, train.targets, history_bins)
    nn_preds = trainer.predict(model, sequence_test)
    nn_metrics = {
        "r2": r2_score(test.targets, nn_preds),
        "pearson_r": pearson_r(test.targets, nn_preds),
        "rmse": rmse(test.targets, nn_preds),
    }

    latency_curve = {}
    update_bins = max(1, int(config["streaming"]["update_ms"] / config["preprocessing"]["bin_ms"]))
    for latency in config["streaming"]["latencies_ms"]:
        latency_bins = max(0, int(latency / config["preprocessing"]["bin_ms"]))
        preds, aligned_targets = simulate_streaming(
            features=sequence_test,
            targets=test.targets,
            latency_bins=latency_bins,
            update_bins=update_bins,
            predictor=lambda x: trainer.predict(model, x),
        )
        latency_curve[latency] = r2_score(aligned_targets, preds) if len(preds) else 0.0

    out_dir = pathlib.Path(config["report"]["out_dir"])
    write_report(out_dir, baseline_metrics, nn_metrics, latency_curve)

    print("Baseline R²: {:.3f}".format(baseline_metrics["r2"]))
    print("GRU R²: {:.3f}".format(nn_metrics["r2"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
