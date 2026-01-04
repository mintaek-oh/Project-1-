from __future__ import annotations

import pathlib
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class ReportArtifacts:
    report_path: pathlib.Path
    latency_plot_path: pathlib.Path


def write_report(
    out_dir: pathlib.Path,
    baseline_metrics: dict[str, float],
    nn_metrics: dict[str, float],
    latency_curve: dict[int, float],
) -> ReportArtifacts:
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.md"
    latency_plot_path = out_dir / "latency_tradeoff.png"

    latencies = np.array(sorted(latency_curve))
    scores = np.array([latency_curve[lat] for lat in latencies])

    plt.figure(figsize=(6, 4))
    plt.plot(latencies, scores, marker="o")
    plt.xlabel("Latency (ms)")
    plt.ylabel("R² (streaming)")
    plt.title("Latency–Accuracy Trade-off")
    plt.tight_layout()
    plt.savefig(latency_plot_path, dpi=150)
    plt.close()

    report_content = """
# Real-time Neural Decoding Report

## Baseline Decoder (Ridge)
- R²: {baseline_r2:.3f}
- Pearson r: {baseline_r:.3f}
- RMSE: {baseline_rmse:.3f}

## NN Decoder (GRU)
- R²: {nn_r2:.3f}
- Pearson r: {nn_r:.3f}
- RMSE: {nn_rmse:.3f}

## Streaming Latency Trade-off
![Latency-Accuracy Trade-off](latency_tradeoff.png)
""".format(
        baseline_r2=baseline_metrics["r2"],
        baseline_r=baseline_metrics["pearson_r"],
        baseline_rmse=baseline_metrics["rmse"],
        nn_r2=nn_metrics["r2"],
        nn_r=nn_metrics["pearson_r"],
        nn_rmse=nn_metrics["rmse"],
    )

    report_path.write_text(report_content.strip() + "\n")
    return ReportArtifacts(report_path=report_path, latency_plot_path=latency_plot_path)
