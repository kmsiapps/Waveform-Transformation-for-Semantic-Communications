"""CSI datasets derived from the repository's TR 38.901 channel generators."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from semantic_otfs.channels.scenarios import generate_channels as generate_scenario_channels
from semantic_otfs.channels.threegpp import generate_channels as generate_tdl_channels


ENVIRONMENTS = ("TDL-A", "TDL-B", "TDL-C", "TDL-D", "TDL-E", "UMi", "UMa", "RMa")


def taps_to_frequency_response(realization, num_subcarriers: int = 256) -> np.ndarray:
    """Convert repository taps [lag,rx,tx] to downlink CSI [subcarrier,tx]."""

    taps = np.asarray(realization.taps, dtype=np.complex64)
    if taps.ndim != 3 or taps.shape[1] != 1:
        raise ValueError(f"CSI feedback expects taps [lag,1,tx], got {taps.shape}")
    response = np.fft.fft(taps[:, 0, :], n=int(num_subcarriers), axis=0)
    # The stored tap index zero represents l_min=-reference_delay_samples.
    # Restore the physical lag origin before returning the frequency response.
    k = np.arange(int(num_subcarriers), dtype=np.float64)[:, None]
    phase = np.exp(
        2j * np.pi * k * int(realization.reference_delay_samples) / int(num_subcarriers)
    )
    return (response * phase).astype(np.complex64)


def normalize_csi_power(csi: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize each CSI sample to unit average spatial-frequency power."""

    scale = np.sqrt(max(float(np.mean(np.abs(csi) ** 2)), eps))
    return (np.asarray(csi, dtype=np.complex64) / scale).astype(np.complex64)


def _generate_environment_batch(
    environment: str,
    seeds: list[int],
    *,
    num_tx_antennas: int,
    num_subcarriers: int,
    subcarrier_spacing_hz: float,
    carrier_frequency_hz: float,
    delay_spread_s: float,
    device: str,
):
    common = dict(
        carrier_frequency_hz=float(carrier_frequency_hz),
        sampling_rate_hz=float(num_subcarriers) * float(subcarrier_spacing_hz),
        num_rx_ant=1,
        num_tx_ant=int(num_tx_antennas),
        seeds=seeds,
        batch_seed=int(seeds[0]),
        normalize=True,
        direction="downlink",
        antenna_pattern="omni",
        device=device,
    )
    if environment.startswith("TDL-"):
        return generate_tdl_channels(
            family="TDL",
            profile=environment.split("-", 1)[1],
            delay_spread_s=float(delay_spread_s),
            **common,
        )
    return generate_scenario_channels(scenario=environment, **common)


def generate_csi_split(
    output_dir: str | Path,
    split: str,
    num_samples: int,
    seed: int,
    *,
    batch_size: int = 128,
    environments=ENVIRONMENTS,
    num_subcarriers: int = 256,
    num_tx_antennas: int = 32,
    subcarrier_spacing_hz: float = 15e3,
    carrier_frequency_hz: float = 2.2e9,
    delay_spread_s: float = 300e-9,
    device: str = "cpu",
    overwrite: bool = False,
) -> dict:
    """Generate one balanced split as an mmap-friendly complex64 NPY file."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / f"{split}.npy"
    environment_path = output_dir / f"{split}_environments.npy"
    manifest_path = output_dir / f"{split}_manifest.json"
    if data_path.exists() and environment_path.exists() and manifest_path.exists() and not overwrite:
        return json.loads(manifest_path.read_text())
    if int(num_samples) <= 0:
        raise ValueError("num_samples must be positive")
    environments = tuple(str(value) for value in environments)
    unknown = set(environments) - set(ENVIRONMENTS)
    if unknown:
        raise ValueError(f"unknown TR 38.901 environments: {sorted(unknown)}")

    rng = np.random.default_rng(int(seed))
    labels = np.resize(np.asarray(environments, dtype="U8"), int(num_samples))
    rng.shuffle(labels)
    sample_seeds = rng.integers(1, np.iinfo(np.int32).max, size=int(num_samples), dtype=np.int64)

    partial_path = data_path.with_suffix(".partial.npy")
    data = np.lib.format.open_memmap(
        partial_path,
        mode="w+",
        dtype=np.complex64,
        shape=(int(num_samples), int(num_subcarriers), int(num_tx_antennas)),
    )
    try:
        for environment in environments:
            indices = np.flatnonzero(labels == environment)
            for start in range(0, indices.size, int(batch_size)):
                selected = indices[start : start + int(batch_size)]
                seeds = [int(value) for value in sample_seeds[selected]]
                realizations = _generate_environment_batch(
                    environment,
                    seeds,
                    num_tx_antennas=num_tx_antennas,
                    num_subcarriers=num_subcarriers,
                    subcarrier_spacing_hz=subcarrier_spacing_hz,
                    carrier_frequency_hz=carrier_frequency_hz,
                    delay_spread_s=delay_spread_s,
                    device=device,
                )
                values = np.stack(
                    [
                        normalize_csi_power(
                            taps_to_frequency_response(value, num_subcarriers)
                        )
                        for value in realizations
                    ]
                )
                data[selected] = values
                data.flush()
                print(
                    f"[{split}] {environment}: {min(start + selected.size, indices.size)}/{indices.size}",
                    flush=True,
                )
    except BaseException:
        del data
        raise
    del data
    os.replace(partial_path, data_path)
    np.save(environment_path, labels)
    manifest = {
        "split": str(split),
        "data": str(data_path.resolve()),
        "environments": str(environment_path.resolve()),
        "num_samples": int(num_samples),
        "shape": [int(num_samples), int(num_subcarriers), int(num_tx_antennas)],
        "dtype": "complex64",
        "seed": int(seed),
        "channel_environments": list(environments),
        "standard": "3GPP TR 38.901",
        "generator": "semantic_otfs.channels.threegpp/scenarios",
        "carrier_frequency_hz": float(carrier_frequency_hz),
        "subcarrier_spacing_hz": float(subcarrier_spacing_hz),
        "sampling_rate_hz": float(num_subcarriers) * float(subcarrier_spacing_hz),
        "delay_spread_s": float(delay_spread_s),
        "num_rx_antennas": 1,
        "num_tx_antennas": int(num_tx_antennas),
        "normalization": "unit RMS power per spatial-frequency sample",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


class CSIArrayDataset:
    """Lazy PyTorch-compatible view over a generated complex CSI array."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._array = None

    @property
    def array(self):
        if self._array is None:
            self._array = np.load(self.path, mmap_mode="r")
        return self._array

    def __len__(self) -> int:
        return int(self.array.shape[0])

    def __getitem__(self, index: int):
        # Copy detaches the tensor from NumPy's read-only mmap warning while
        # retaining mmap-backed, on-demand sample loading.
        return np.array(self.array[int(index)], dtype=np.complex64, copy=True)
