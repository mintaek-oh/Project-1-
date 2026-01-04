from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np
from pynwb import NWBHDF5IO


def _find_position_series(nwb):
    for module in nwb.processing.values():
        if "Position" in module.data_interfaces:
            position = module.data_interfaces["Position"]
            if position.spatial_series:
                return next(iter(position.spatial_series.values()))
    for acquisition in nwb.acquisition.values():
        if acquisition.neurodata_type == "Position":
            if acquisition.spatial_series:
                return next(iter(acquisition.spatial_series.values()))
        if acquisition.neurodata_type == "SpatialSeries":
            return acquisition
    return None


@dataclass
class NeuralData:
    spike_times: list[np.ndarray]
    position: np.ndarray
    position_times: np.ndarray


def load_nwb(path: pathlib.Path) -> NeuralData:
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        nwb = io.read()
        if nwb.units is None:
            raise ValueError("NWB file has no units table for spike times.")
        units_df = nwb.units.to_dataframe()
        spike_times = [np.asarray(times) for times in units_df["spike_times"]]
        series = _find_position_series(nwb)
        if series is None:
            raise ValueError("No Position/SpatialSeries found in NWB file.")
        data = np.asarray(series.data)
        if series.timestamps is not None:
            timestamps = np.asarray(series.timestamps)
        else:
            rate = float(series.rate)
            starting_time = float(series.starting_time)
            timestamps = starting_time + np.arange(data.shape[0]) / rate
        return NeuralData(spike_times=spike_times, position=data, position_times=timestamps)
