# Real-time Neural Decoding Pipeline (Project 1)

End-to-end, reproducible pipeline for decoding kinematics from intracortical spike trains using open NWB data. The pipeline includes:

- NWB/DANDI data download
- Spike binning, history features, z-score normalization
- Baseline decoder (Ridge)
- Neural decoder (GRU)
- Real-time streaming simulator with latency/update cadence
- Automatic report generation with metrics and a latency–accuracy curve

## Quickstart

```bash
make reproduce
```

This runs data download (if configured), preprocessing, training, evaluation, and report generation.

## Data

The default configuration targets a DANDI dataset and asset path (configurable). You can also point to local NWB files.

Update `rt_neural_decoding/configs/default.yaml`:

```yaml
data:
  raw_dir: data/raw
  dandi:
    dandiset_id: "000130"
    asset_path: "sub-Han/session-1/sub-Han_ses-1_ecephys.nwb"
    version: "draft"
  nwb_paths: []
  use_synthetic_if_missing: true
```

If DANDI download is unavailable, set `nwb_paths` to local files or keep the synthetic fallback for a dry run.

## Outputs

- `reports/report.md`: metrics summary
- `reports/latency_tradeoff.png`: latency–accuracy plot

## Reproducibility

The pipeline is fully scripted. It executes these stages:

1. Data download/ingest
2. Preprocessing + feature engineering
3. Training baseline + GRU decoders
4. Streaming simulation & evaluation
5. Report generation

## Example Metrics

The report contains R², Pearson r, and RMSE, plus a latency–accuracy trade-off curve.

## Requirements

```bash
pip install -r requirements.txt
```
