"""Regenerate the non-USRP Magazine datasets with canonical components."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from semantic_otfs.channels import TappedChannel
from semantic_otfs.plotting.paper import (
    plot_magazine_papr_run,
    plot_magazine_symbol_distribution_run,
    plot_magazine_tf_noise_run,
    plot_magazine_time_distribution_run,
)
from semantic_otfs.receiver import Receiver
from semantic_otfs.statistics import excess_kurtosis
from semantic_otfs.transports import SimulationTransport
from semantic_otfs.types import EncodedPayload, TrialContext
from semantic_otfs.waveforms import FramedMIMOWaveform
from semantic_otfs.waveforms.payload import (
    WAVEFORMS as MAGAZINE_WAVEFORMS,
    compute_papr_db,
    downsample_1d,
    load_symbol_sources,
    payload_to_tx_waveform,
)


SOURCE_ORDER = ("cifar|cifar", "imgnt|imgnt", "imgnt|kodak")
PAPR_SOURCES = ("imgnt|imgnt", "QAM-16")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _density(values: np.ndarray, bins: np.ndarray):
    histogram, edges = np.histogram(values, bins=bins, density=True)
    return (
        (0.5 * (edges[:-1] + edges[1:])).astype(np.float32),
        histogram.astype(np.float32),
    )


def generate_symbol_distribution(
    run_dir: str | Path, samples_per_source: int = 128, seed: int = 1234
) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    sources, source_metadata = load_symbol_sources(samples_per_source, seed)
    rng = np.random.default_rng(seed + 17)
    bins = np.linspace(-5.0, 5.0, 181)
    artifacts = {"bins": bins.astype(np.float32)}
    rows = []
    for source in SOURCE_ORDER:
        chunks = []
        for sample in sources[source]:
            components = np.concatenate([sample.real.ravel(), sample.imag.ravel()])
            chunks.append(downsample_1d(components, 4096, rng).astype(np.float32))
        values = np.concatenate(chunks)
        values = (values - values.mean()) / max(float(values.std()), 1e-12)
        centers, density = _density(values, bins)
        key = source.replace("|", "__").replace("-", "_")
        artifacts[f"{key}__centers"] = centers
        artifacts[f"{key}__density"] = density
        artifacts[f"{key}__components"] = values.astype(np.float32)
        rows.append(
            {
                "source": source,
                "selected_samples": len(sources[source]),
                "component_count": values.size,
                "sample_length": source_metadata[source]["sample_length"],
                "excess_kurtosis": excess_kurtosis(values),
            }
        )
    np.savez_compressed(run_dir / "artifacts.npz", **artifacts)
    _write_csv(run_dir / "source_kurtosis.csv", rows)
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "generator": "semantic_otfs.studies.magazine.generate_symbol_distribution",
                "seed": seed,
                "samples_per_source": samples_per_source,
                "sources": source_metadata,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_magazine_symbol_distribution_run(run_dir)
    return run_dir


def generate_papr(
    run_dir: str | Path, samples_per_source: int = 128, seed: int = 1234
) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    sources, source_metadata = load_symbol_sources(samples_per_source, seed)
    artifacts = {"source_names": np.asarray(PAPR_SOURCES, dtype="<U32")}
    rows = []
    for source_index, source in enumerate(PAPR_SOURCES):
        for waveform_index, waveform in enumerate(MAGAZINE_WAVEFORMS):
            values = []
            for sample_index, sample in enumerate(sources[source]):
                transform_seed = (
                    seed + source_index * 100_003 + waveform_index * 1_009
                    + sample_index * 17
                )
                tx = payload_to_tx_waveform(sample, waveform, transform_seed)
                values.append(compute_papr_db(tx["waveform"]))
            values = np.asarray(values, dtype=np.float32)
            key = f"{source.replace('|', '__')}__{waveform.name.replace('-', '_')}"
            artifacts[key] = values
            rows.append(
                {
                    "source": source,
                    "waveform": waveform.name,
                    "count": values.size,
                    "papr_mean_db": float(values.mean()),
                    "papr_std_db": float(values.std()),
                    "papr_p90_db": float(np.percentile(values, 90)),
                    "papr_p99_db": float(np.percentile(values, 99)),
                }
            )
    np.savez_compressed(run_dir / "artifacts.npz", **artifacts)
    _write_csv(run_dir / "papr_summary.csv", rows)
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "generator": "semantic_otfs.studies.magazine.generate_papr",
                "seed": seed,
                "samples_per_source": samples_per_source,
                "sources": {source: source_metadata[source] for source in PAPR_SOURCES},
                "waveforms": [waveform.to_dict() for waveform in MAGAZINE_WAVEFORMS],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_magazine_papr_run(run_dir)
    return run_dir


def generate_waveform_distribution(
    run_dir: str | Path, samples_per_source: int = 128, seed: int = 1234
) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    sources, _ = load_symbol_sources(samples_per_source, seed)
    samples = sources["imgnt|imgnt"]
    rng = np.random.default_rng(seed + 29)
    bins = np.linspace(-5.0, 5.0, 181)
    artifacts = {"bins": bins.astype(np.float32)}
    rows = []
    for waveform_index, waveform in enumerate(MAGAZINE_WAVEFORMS):
        chunks = []
        for sample_index, sample in enumerate(samples):
            tx = payload_to_tx_waveform(
                sample, waveform, seed + sample_index * 1_009 + waveform_index * 17
            )["waveform"].real
            chunks.append(downsample_1d(tx, 4096, rng).astype(np.float32))
        values = np.concatenate(chunks)
        values = (values - values.mean()) / max(float(values.std()), 1e-12)
        centers, density = _density(values, bins)
        key = waveform.name.replace("-", "_")
        artifacts[f"{key}__centers"] = centers
        artifacts[f"{key}__density"] = density
        artifacts[f"{key}__real_values"] = values.astype(np.float32)
        rows.append(
            {
                "waveform": waveform.name,
                "sample_count": len(samples),
                "point_count": values.size,
                "excess_kurtosis": excess_kurtosis(values),
            }
        )
    np.savez_compressed(run_dir / "artifacts.npz", **artifacts)
    _write_csv(run_dir / "kurtosis_summary.csv", rows)
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "generator": "semantic_otfs.studies.magazine.generate_waveform_distribution",
                "source": "imgnt|imgnt",
                "seed": seed,
                "samples_per_source": samples_per_source,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_magazine_time_distribution_run(run_dir)
    return run_dir


def _tf_window(values: np.ndarray, start_slot: int = 1, slots: int = 20):
    start = start_slot * 7
    stop = (start_slot + slots) * 7
    return values[start:stop]


def generate_tf_noise(
    run_dir: str | Path, trials: int = 16, seed: int = 1234
) -> Path:
    """Generate post-equalization TF-SNR maps with the current receiver."""

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    sources, _ = load_symbol_sources(1, seed)
    payload = EncodedPayload(np.asarray(sources["imgnt|imgnt"][0]).reshape(-1))
    taps = np.zeros((5, 2, 2), dtype=np.complex64)
    taps[0] = np.asarray([[1.0, 0.12], [0.08, 0.92]], np.complex64)
    taps[2] = np.asarray([[0.28j, 0.04], [0.06, -0.22j]], np.complex64)
    taps[4] = np.asarray([[0.12, 0.02j], [-0.03j, 0.10]], np.complex64)
    transport = SimulationTransport(TappedChannel(taps, snr_db=16.0, device="numpy"))
    names = ("raw", "DUP", "DFT-S-OFDM")
    artifacts = {}
    rows = []
    for waveform_index, name in enumerate(names):
        waveform = FramedMIMOWaveform(name, model_snr_db=10, scs_khz=15)
        receiver = Receiver(layout=waveform.layout, equalizer="ZF", device="numpy")
        signal_sum = np.zeros_like(waveform.resource_grid.real, dtype=np.float64)
        error_sum = np.zeros_like(signal_sum)
        for trial in range(int(trials)):
            context = TrialContext(
                trial,
                "imgnt|imgnt/0",
                name,
                seed,
                seed + 1000 + trial,
                seed + 4000 + waveform_index * 100 + trial,
                seed,
                {"snr_db": 16.0},
            )
            frame = waveform.transmit(payload, context)
            received = transport.transmit(frame, context)
            grid, _ = receiver.synchronize(
                np.asarray(received.samples).T,
                sync_reference=waveform.reference,
                dmrs=waveform.dmrs,
                dmrs_symbol=waveform.dmrs_symbol,
            )
            estimate = receiver.estimate_channel(
                grid,
                dmrs=waveform.dmrs,
                dmrs_symbol=waveform.dmrs_symbol,
                channel_truth=received.channel_truth,
            )
            equalized, _ = receiver.detect(
                grid,
                estimate,
                dmrs=waveform.dmrs,
                dmrs_symbol=waveform.dmrs_symbol,
            )
            signal_sum += np.abs(frame.resource_grid) ** 2
            error_sum += np.abs(equalized - frame.resource_grid) ** 2
        signal = np.mean(signal_sum / trials, axis=0).reshape(-1, 72)
        error = np.mean(error_sum / trials, axis=0).reshape(-1, 72)
        snr_map = np.full(signal.shape, np.nan, dtype=np.float32)
        active = signal > 1e-12
        snr_map[active] = 10 * np.log10(signal[active] / np.maximum(error[active], 1e-12))
        selected = _tf_window(snr_map)
        artifacts[f"{name}_snr_map_db"] = selected
        artifacts[f"{name}_snr_map_db_full"] = snr_map
        rows.append(
            {
                "config": name,
                "trials": trials,
                "snr_mean_db": float(np.nanmean(selected)),
                "snr_std_db": float(np.nanstd(selected)),
            }
        )
    np.savez_compressed(run_dir / "tf_noise_maps.npz", **artifacts)
    _write_csv(run_dir / "summary.csv", rows)
    configs = [
        {
            "name": name,
            "baseband_mod": "OFDM" if name == "DFT-S-OFDM" else ("SFFT" if name == "DUP" else "OFDM"),
            "op_order": "DUP" if name == "DUP" else "",
            "resource_dft_spreading": name == "DFT-S-OFDM",
        }
        for name in names
    ]
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "generator": "semantic_otfs.studies.magazine.generate_tf_noise",
                "seed": seed,
                "n_trials": trials,
                "configs": configs,
                "channel": "fixed 2x2 five-tap NumPy channel",
                "equalizer": "ZF",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_magazine_tf_noise_run(run_dir)
    return run_dir


def generate_all(output_root: str | Path) -> dict[str, str]:
    root = Path(output_root)
    outputs = {
        "symbol_distribution": generate_symbol_distribution(root / "symbol-distribution"),
        "papr": generate_papr(root / "papr"),
        "waveform_distribution": generate_waveform_distribution(root / "waveform-distribution"),
        "tf_noise": generate_tf_noise(root / "tf-noise"),
    }
    return {name: str(path.resolve()) for name, path in outputs.items()}
