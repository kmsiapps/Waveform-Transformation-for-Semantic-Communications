"""Paired multi-sample DeepMIMO CSI waveform benchmark.

The radio conditions deliberately match ``jsac_multi_image``.  Only the task,
model adapter, fixed source samples, and reconstruction metric are changed.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

from semantic_otfs.channels import AWGNChannel
from semantic_otfs.channels.impairments import validate_legacy_phy
from semantic_otfs.files import sha256
from semantic_otfs.models import ADJSCCCsiCodec, PackedADJSCCCsiCodec
from semantic_otfs.receiver import Receiver
from semantic_otfs.runner import run_study
from semantic_otfs.store import JsonlRunStore
from semantic_otfs.tasks import CSICompressionTask, PackedCSICompressionTask
from semantic_otfs.transports import SimulationTransport
from semantic_otfs.types import TrialContext
from semantic_otfs.waveforms import FramedMIMOWaveform, SemanticAWGNWaveform

from semantic_otfs.studies.jsac_new import (
    CHANNELS,
    EQUALIZERS,
    WAVEFORMS,
    _receiver_config,
    build_channel,
)


REQUIRED = {
    "run_root",
    "dataset_root",
    "dataset_split",
    "checkpoint",
    "model_snr_db",
    "sample_count",
    "scs_khz",
    "trials_per_sample_channel_scs",
    "awgn_trials_per_sample",
    "snr_db",
    "target_esnr_db",
    "curve_esnr_db",
    "bootstrap_repetitions",
    "batch_size",
    "parallel_workers",
    "seed",
}


def _at_snr(mapping: dict, model_snr_db: int):
    if model_snr_db in mapping:
        return mapping[model_snr_db]
    key = str(int(model_snr_db))
    if key in mapping:
        return mapping[key]
    raise KeyError(f"missing setting for model SNR {model_snr_db}: {mapping}")


def _resolve(path: str | Path, repository_root: str | Path) -> Path:
    value = Path(path)
    if not value.is_absolute():
        value = Path(repository_root) / value
    return value.resolve()


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = REQUIRED - set(config)
    if missing:
        raise ValueError(f"missing CSI waveform settings: {sorted(missing)}")
    if int(config["model_snr_db"]) != 10:
        raise ValueError("the available fixed-SNR CSI checkpoint requires model_snr_db: 10")
    if int(config["sample_count"]) != 24:
        raise ValueError("sample_count must be 24 to match the JSAC multi-image design")
    if tuple(map(int, config["scs_khz"])) != (15, 30, 60):
        raise ValueError("scs_khz must be [15, 30, 60]")
    if tuple(config.get("channels", CHANNELS)) != CHANNELS:
        raise ValueError(f"channels must be {CHANNELS}")
    if tuple(config.get("waveforms", WAVEFORMS)) != WAVEFORMS:
        raise ValueError(f"waveforms must be {WAVEFORMS}")
    if str(config["dataset_split"]) != "val":
        raise ValueError("dataset_split must be val for this pre-specified study")
    model_snr = int(config["model_snr_db"])
    for equalizer in EQUALIZERS:
        interval = _at_snr(config["snr_db"], model_snr)[equalizer]
        if len(interval) != 2 or float(interval[0]) >= float(interval[1]):
            raise ValueError(f"invalid {equalizer} SNR interval: {interval}")
    for name in ("target_esnr_db", "curve_esnr_db"):
        interval = _at_snr(config[name], model_snr)
        if len(interval) != 2 or float(interval[0]) >= float(interval[1]):
            raise ValueError(f"invalid {name}: {interval}")
    if int(config["trials_per_sample_channel_scs"]) < 1:
        raise ValueError("trials_per_sample_channel_scs must be positive")
    if int(config["awgn_trials_per_sample"]) < 3:
        raise ValueError("awgn_trials_per_sample must be at least three")
    if int(config["parallel_workers"]) < 1:
        raise ValueError("parallel_workers must be positive")
    sources_per_packet = int(config.get("sources_per_packet", 1))
    if sources_per_packet < 1:
        raise ValueError("sources_per_packet must be positive")
    config.update(
        {
            "config_path": str(path),
            "channels": list(CHANNELS),
            "waveforms": list(WAVEFORMS),
            "equalizers": list(EQUALIZERS),
            "scs_khz": [15, 30, 60],
            "device": str(config.get("device", "cuda:0")),
            "sources_per_packet": sources_per_packet,
            "model_batch_size": int(config.get("model_batch_size", 32)),
            # The shared JSAC cubic-bootstrap helper uses the historical image
            # key.  Keep a read-only alias while the CSI-facing configuration
            # remains explicit about samples.
            "awgn_trials_per_image": int(config["awgn_trials_per_sample"]),
        }
    )
    delay_spread_ns = float(config.get("tdl_delay_spread_ns", 300.0))
    if not np.isfinite(delay_spread_ns) or delay_spread_ns <= 0:
        raise ValueError("tdl_delay_spread_ns must be positive")
    config["tdl_delay_spread_ns"] = delay_spread_ns
    legacy_phy = validate_legacy_phy(config.get("legacy_phy"))
    if legacy_phy is not None:
        config["legacy_phy"] = legacy_phy
    else:
        config.pop("legacy_phy", None)
    return config


def resolve_run_root(config: dict, repository_root: str | Path) -> Path:
    return _resolve(config["run_root"], repository_root)


def _dataset_paths(config: dict, repository_root: Path) -> tuple[Path, Path]:
    root = _resolve(config["dataset_root"], repository_root)
    split = str(config["dataset_split"])
    return root / f"{split}.npy", root / f"{split}_links.npy"


def _balanced_indices(links: np.ndarray, sample_count: int) -> list[int]:
    groups = sorted(
        (int(tx), int(rx))
        for tx in np.unique(links["tx_set"])
        for rx in np.unique(links["rx_set"])
        if np.any((links["tx_set"] == tx) & (links["rx_set"] == rx))
    )
    if sample_count % len(groups):
        raise ValueError(f"sample_count {sample_count} is not divisible by {len(groups)} link groups")
    per_group = sample_count // len(groups)
    selected: list[int] = []
    for tx_set, rx_set in groups:
        rows = np.flatnonzero(
            (links["tx_set"] == tx_set) & (links["rx_set"] == rx_set)
        )
        positions = np.linspace(0, len(rows) - 1, per_group + 2, dtype=np.int64)[1:-1]
        selected.extend(int(rows[position]) for position in positions)
    return selected


def _materialize_samples(config: dict, repository_root: Path, run_root: Path) -> list[str]:
    data_path, link_path = _dataset_paths(config, repository_root)
    data = np.load(data_path, mmap_mode="r")
    links = np.load(link_path, mmap_mode="r")
    packet_count = int(config["sample_count"])
    sources_per_packet = int(config.get("sources_per_packet", 1))
    # Retain exactly the same balanced targets as the unpacked benchmark.
    # The following selected CSI matrices provide cyclic traffic context, so
    # every source remains the designated target exactly once.
    target_indices = _balanced_indices(links, packet_count)
    sample_dir = run_root / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    samples = []
    for sample_index in range(packet_count):
        packet_indices = [
            target_indices[(sample_index + offset) % packet_count]
            for offset in range(sources_per_packet)
        ]
        target_index = sample_index % sources_per_packet
        target_source = packet_indices.pop(0)
        packet_indices.insert(target_index, target_source)
        value = np.stack(
            [
                np.asarray(data[source_index], dtype=np.complex64)
                for source_index in packet_indices
            ]
        )
        if sources_per_packet > 1:
            path = sample_dir / f"deepmimo_val_packet_{sample_index:02d}.npz"
            if path.exists():
                with np.load(path) as existing:
                    same = (
                        np.array_equal(existing["csi"], value)
                        and int(existing["target_index"]) == target_index
                    )
                if not same:
                    raise RuntimeError(f"materialized sample changed: {path}")
            else:
                np.savez_compressed(path, csi=value, target_index=target_index)
        else:
            path = sample_dir / f"deepmimo_val_{sample_index:02d}.npy"
            value = value[0]
            if path.exists():
                existing = np.load(path)
                if existing.shape != value.shape or not np.array_equal(existing, value):
                    raise RuntimeError(f"materialized sample changed: {path}")
            else:
                np.save(path, value)
        samples.append(str(path.resolve()))
        source_rows = []
        for source_index in packet_indices:
            link = links[source_index]
            source_rows.append(
                {
                    "source_index": int(source_index),
                    "tx_set": int(link["tx_set"]),
                    "rx_set": int(link["rx_set"]),
                    "rx_index": int(link["rx_index"]),
                }
            )
        rows.append(
            {
                "sample_index": sample_index,
                "sample_path": str(path.relative_to(run_root)),
                "source_split": str(config["dataset_split"]),
                "sources": source_rows,
                "target_index": target_index,
                "target_source_index": int(target_source),
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": sha256(path),
            }
        )
    manifest = {
        "selection": (
            "the same balanced validation targets as the unpacked benchmark, "
            "with cyclic neighboring targets used as packet context"
        ),
        "packet_count": packet_count,
        "sources_per_packet": sources_per_packet,
        "unique_source_count": packet_count,
        "source_slots": packet_count * sources_per_packet,
        "source_data": str(data_path),
        "source_links": str(link_path),
        "samples": rows,
    }
    manifest_path = sample_dir / "selection_manifest.json"
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(manifest_path)
    return samples


def _samples(config: dict, repository_root: Path) -> list[str]:
    run_root = resolve_run_root(config, repository_root)
    manifest_path = run_root / "samples" / "selection_manifest.json"
    if not manifest_path.is_file():
        return _materialize_samples(config, repository_root, run_root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = [str((run_root / row["sample_path"]).resolve()) for row in manifest["samples"]]
    if len(samples) != int(config["sample_count"]) or any(not Path(path).is_file() for path in samples):
        raise RuntimeError(f"incomplete fixed sample set: {manifest_path}")
    return samples


def validate_environment(config: dict, repository_root: str | Path) -> dict:
    repository_root = Path(repository_root).resolve()
    data_path, link_path = _dataset_paths(config, repository_root)
    checkpoint = _resolve(config["checkpoint"], repository_root)
    if not data_path.is_file() or not link_path.is_file():
        raise FileNotFoundError(f"DeepMIMO validation split is incomplete: {data_path.parent}")
    data = np.load(data_path, mmap_mode="r")
    links = np.load(link_path, mmap_mode="r")
    if data.shape[0] != links.shape[0] or tuple(data.shape[1:]) != (256, 32):
        raise RuntimeError(f"unexpected validation arrays: {data.shape}/{links.shape}")
    source_count = int(config["sample_count"])
    indices = _balanced_indices(links, source_count)
    if len(indices) != source_count:
        raise RuntimeError("fixed validation selection is incomplete")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    import torch
    import sionna

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_config = state["model_config"]
    if int(model_config["feedback_symbols"]) != 32 or bool(model_config["adaptive_snr"]):
        raise RuntimeError(f"unexpected CSI checkpoint configuration: {model_config}")
    feedback_symbols = int(model_config["feedback_symbols"])
    packed_symbols = feedback_symbols * int(config["sources_per_packet"])
    if int(config["sources_per_packet"]) > 1 and packed_symbols % 72:
        raise RuntimeError(
            f"packed payload must avoid OFDM padding: {packed_symbols} is not divisible by 72"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        raise RuntimeError(f"four GPUs are required; PyTorch sees {torch.cuda.device_count()}")
    free_bytes = shutil.disk_usage(repository_root).free
    if free_bytes < 10 * 1024**3:
        raise RuntimeError(f"at least 10 GiB free disk is required; found {free_bytes / 1024**3:.1f} GiB")
    observations = (
        len(EQUALIZERS)
        * len(config["scs_khz"])
        * len(CHANNELS)
        * len(WAVEFORMS)
        * int(config["sample_count"])
        * int(config["trials_per_sample_channel_scs"])
    )
    return {
        "status": "passed",
        "simulation_started": False,
        "observations": observations,
        "awgn_observations": int(config["sample_count"]) * int(config["awgn_trials_per_sample"]),
        "samples": int(config["sample_count"]),
        "sources_per_packet": int(config["sources_per_packet"]),
        "unique_source_count": source_count,
        "source_slots": source_count * int(config["sources_per_packet"]),
        "feedback_symbols_per_source": feedback_symbols,
        "feedback_symbols_per_packet": packed_symbols,
        "source_split": str(config["dataset_split"]),
        "source_shape": list(data.shape),
        "selected_source_indices": indices,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_epoch": int(state.get("epoch", -1)),
        "checkpoint_best_nmse_db": float(10.0 * np.log10(float(state["best_nmse"]))),
        "torch": torch.__version__,
        "sionna": sionna.__version__,
        "cuda_devices": torch.cuda.device_count(),
        "free_disk_gib": round(free_bytes / 1024**3, 1),
    }


def initialize_run(config: dict, repository_root: str | Path) -> Path:
    repository_root = Path(repository_root).resolve()
    run_root = resolve_run_root(config, repository_root)
    for name in ("measurements", "analysis", "figures", "logs", "status", "samples"):
        (run_root / name).mkdir(parents=True, exist_ok=True)
    samples = _materialize_samples(config, repository_root, run_root)
    canonical_config = json.loads(json.dumps(config, sort_keys=True))
    manifest = {
        "status": "initialized",
        "estimand": (
            f"fixed equal-weight average over {len(samples)} pre-selected DeepMIMO "
            f"validation targets, each transmitted in a packet containing "
            f"{int(config['sources_per_packet'])} CSI sources, under uniform "
            "TR 38.901 environment and subcarrier spacing"
        ),
        "task": "CSI compression",
        "model": str(config.get("model_description", "fixed-10-dB ADJSCC-CsiNet+")),
        "metric": "NMSE in dB",
        "paired_randomness": True,
        "bootstrap_unit": (
            "channel realization within fixed CSI-target packet/channel/SCS strata"
        ),
        "sample_count": len(samples),
        "sources_per_packet": int(config["sources_per_packet"]),
        "unique_source_count": len(samples),
        "source_slots": len(samples) * int(config["sources_per_packet"]),
        "config": canonical_config,
    }
    manifest_path = run_root / "study_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("config") != canonical_config:
            raise RuntimeError(f"configuration changed after initialization: {manifest_path}")
        previous.update({key: value for key, value in manifest.items() if key not in {"status", "config"}})
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(previous, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(manifest_path)
    else:
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(manifest_path)

    source_paths = [
        Path(config["config_path"]),
        repository_root / "semantic_otfs/studies/csi_waveform_multi.py",
        repository_root / "semantic_otfs/studies/csi_waveform_multi_analysis.py",
        repository_root / "semantic_otfs/models/csi_adjscc.py",
        repository_root / "semantic_otfs/tasks/csi_compression.py",
        repository_root / "scripts/run_csi_waveform_multi.py",
        repository_root / "scripts/launch_csi_waveform_multi.sh",
        repository_root / "scripts/check_csi_waveform_multi_status.py",
        _resolve(config["checkpoint"], repository_root),
    ]
    code_manifest = [
        {
            "path": str(path.relative_to(repository_root)) if path.is_relative_to(repository_root) else str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in source_paths
        if path.is_file()
    ]
    code_path = run_root / "code_manifest.json"
    if code_path.exists():
        if json.loads(code_path.read_text(encoding="utf-8")) != code_manifest:
            raise RuntimeError("source/checkpoint hashes changed; select a new run_root")
    else:
        temporary = code_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(code_manifest, indent=2), encoding="utf-8")
        temporary.replace(code_path)
    return run_root


def _seed_triplet(base_seed: int, channel_index: int, sample_index: int, local_trial: int):
    return np.random.SeedSequence(
        [int(base_seed), int(channel_index), int(sample_index), int(local_trial)]
    ).generate_state(3)


def _input_snr(
    config: dict,
    equalizer: str,
    channel_index: int,
    sample_index: int,
    local_trial: int,
) -> float:
    interval = _at_snr(config["snr_db"], int(config["model_snr_db"]))[equalizer]
    seed = _seed_triplet(
        int(config["seed"]) + 50_000, channel_index, sample_index, local_trial
    )[0]
    return float(np.random.default_rng(int(seed)).uniform(*map(float, interval)))


def _trials(
    config: dict,
    samples: list[str],
    equalizer: str,
    scs_khz: int,
    channel: str,
    channel_index: int,
    waveform: str,
) -> list[TrialContext]:
    count = int(config["trials_per_sample_channel_scs"])
    output = []
    for sample_index, sample in enumerate(samples):
        for local_trial in range(count):
            seeds = _seed_triplet(int(config["seed"]), channel_index, sample_index, local_trial)
            output.append(
                TrialContext(
                    trial_id=sample_index * count + local_trial,
                    sample_id=sample,
                    condition_id=f"{channel}/{waveform}",
                    base_seed=int(config["seed"]),
                    channel_seed=int(seeds[1]),
                    noise_seed=int(seeds[2]),
                    transform_seed=int(config["seed"]),
                    metadata={
                        "model_snr_db": int(config["model_snr_db"]),
                        "channel": channel,
                        "waveform": waveform,
                        "equalizer": equalizer,
                        "scs_khz": int(scs_khz),
                        "sample_index": sample_index,
                        "local_trial": local_trial,
                        "snr_db": _input_snr(
                            config, equalizer, channel_index, sample_index, local_trial
                        ),
                    },
                )
            )
    return output


def _cell_root(config: dict, repository_root: Path, equalizer: str, scs_khz: int, channel_index: int) -> Path:
    channel = CHANNELS[int(channel_index)]
    return (
        resolve_run_root(config, repository_root)
        / "measurements/_cells"
        / str(equalizer).upper()
        / f"scs_{int(scs_khz)}khz"
        / f"channel_{int(channel_index)}_{channel}"
    )


def _line_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def _task(config: dict):
    if int(config.get("sources_per_packet", 1)) > 1:
        return PackedCSICompressionTask()
    return CSICompressionTask()


def _model(config: dict, repository_root: Path):
    checkpoint = _resolve(config["checkpoint"], repository_root)
    model_snr = float(config["model_snr_db"])
    sources_per_packet = int(config.get("sources_per_packet", 1))
    if sources_per_packet > 1:
        return PackedADJSCCCsiCodec(
            checkpoint,
            snr_db=model_snr,
            sources_per_packet=sources_per_packet,
            model_batch_size=int(config.get("model_batch_size", 32)),
        )
    return ADJSCCCsiCodec(checkpoint, snr_db=model_snr)


def run_cell(
    config: dict,
    repository_root: str | Path,
    equalizer: str,
    scs_khz: int,
    channel_index: int,
) -> Path:
    repository_root = Path(repository_root).resolve()
    equalizer = str(equalizer).upper()
    scs_khz = int(scs_khz)
    channel_index = int(channel_index)
    if equalizer not in EQUALIZERS or scs_khz not in config["scs_khz"]:
        raise ValueError(f"invalid cell: {equalizer}/{scs_khz}")
    if not 0 <= channel_index < len(CHANNELS):
        raise ValueError(f"invalid channel index: {channel_index}")
    output = _cell_root(config, repository_root, equalizer, scs_khz, channel_index)
    expected = len(WAVEFORMS) * int(config["sample_count"]) * int(config["trials_per_sample_channel_scs"])
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "completed" and _line_count(output / "records.jsonl") == expected:
            return output

    channel_name = CHANNELS[channel_index]
    samples = _samples(config, repository_root)
    channel = build_channel(
        channel_name,
        config["device"],
        config.get("channel_generation_device", config["device"]),
        int(config.get("channel_generation_batch_size", 512)),
        config.get("legacy_phy"),
        float(config["tdl_delay_spread_ns"]),
    )
    task = _task(config)
    conditions = []
    for waveform_name in WAVEFORMS:
        waveform = FramedMIMOWaveform(
            waveform_name,
            model_snr_db=int(config["model_snr_db"]),
            scs_khz=scs_khz,
        )
        conditions.append(
            (
                _trials(
                    config,
                    samples,
                    equalizer,
                    scs_khz,
                    channel_name,
                    channel_index,
                    waveform_name,
                ),
                waveform,
                SimulationTransport(channel),
                Receiver(
                    config=_receiver_config(config),
                    layout=waveform.layout,
                    equalizer=equalizer,
                    device=config["device"],
                ),
            )
        )
    store = JsonlRunStore(output)
    store.write_config(
        {
            **config,
            "equalizer_active": equalizer,
            "scs_khz_active": scs_khz,
            "channel_active": channel_name,
            "channel_index_active": channel_index,
        }
    )
    store.write_manifest({"status": "running", "started_unix": time.time()})
    run_study(
        conditions,
        task=task,
        model=_model(config, repository_root),
        store=store,
        metric_names=("nmse", "esnr"),
        device=config["device"],
        batch_size=int(config["batch_size"]),
    )
    records = _line_count(output / "records.jsonl")
    if records != expected:
        raise RuntimeError(f"incomplete cell {output}: {records}/{expected}")
    store.write_manifest(
        {
            "status": "completed",
            "completed_unix": time.time(),
            "records": records,
            "equalizer": equalizer,
            "scs_khz": scs_khz,
            "channel": channel_name,
        }
    )
    return output


def jobs(config: dict) -> list[tuple[str, int]]:
    values = [
        (equalizer, channel_index)
        for equalizer in EQUALIZERS
        for channel_index in range(len(CHANNELS))
    ]
    order = np.random.default_rng(int(config["seed"]) + 91_000).permutation(len(values))
    return [values[int(index)] for index in order]


def run_worker(config: dict, repository_root: str | Path, worker_index: int) -> None:
    worker_index = int(worker_index)
    worker_count = int(config["parallel_workers"])
    if not 0 <= worker_index < worker_count:
        raise ValueError(f"worker_index must be in [0, {worker_count - 1}]")
    for equalizer, channel_index in jobs(config)[worker_index::worker_count]:
        for scs_khz in config["scs_khz"]:
            run_cell(config, repository_root, equalizer, scs_khz, channel_index)


def _merged_root(config: dict, repository_root: Path, equalizer: str, scs_khz: int) -> Path:
    return (
        resolve_run_root(config, repository_root)
        / "measurements"
        / f"snr_{int(config['model_snr_db'])}"
        / f"scs_{int(scs_khz)}khz"
        / str(equalizer).upper()
    )


def merge(config: dict, repository_root: str | Path) -> None:
    repository_root = Path(repository_root).resolve()
    expected_cell = len(WAVEFORMS) * int(config["sample_count"]) * int(config["trials_per_sample_channel_scs"])
    for equalizer in EQUALIZERS:
        for scs_khz in config["scs_khz"]:
            output = _merged_root(config, repository_root, equalizer, scs_khz)
            output.mkdir(parents=True, exist_ok=True)
            temporary = output / "records.jsonl.tmp"
            total = 0
            seen = set()
            with temporary.open("w", encoding="utf-8") as destination:
                for channel_index, channel in enumerate(CHANNELS):
                    source = _cell_root(config, repository_root, equalizer, scs_khz, channel_index) / "records.jsonl"
                    if _line_count(source) != expected_cell:
                        raise RuntimeError(f"incomplete cell journal: {source}")
                    with source.open("r", encoding="utf-8") as handle:
                        count = 0
                        for line in handle:
                            record = json.loads(line)
                            condition = str(record["condition_id"])
                            if condition.split("/", 1)[0] != channel:
                                raise RuntimeError(f"wrong channel in {source}: {condition}")
                            key = (condition, int(record["trial_id"]))
                            if key in seen:
                                raise RuntimeError(f"duplicate merged trial: {key}")
                            seen.add(key)
                            destination.write(line if line.endswith("\n") else line + "\n")
                            count += 1
                    if count != expected_cell:
                        raise RuntimeError(f"incomplete cell {source}: {count}/{expected_cell}")
                    total += count
            temporary.replace(output / "records.jsonl")
            store = JsonlRunStore(output)
            store.write_config(
                {
                    **config,
                    "equalizer_active": equalizer,
                    "scs_khz_active": int(scs_khz),
                    "merged_channels": list(CHANNELS),
                }
            )
            store.finalize()
            store.write_manifest(
                {
                    "status": "completed",
                    "completed_unix": time.time(),
                    "records": total,
                    "equalizer": equalizer,
                    "scs_khz": int(scs_khz),
                }
            )


def run_awgn(config: dict, repository_root: str | Path) -> Path:
    repository_root = Path(repository_root).resolve()
    model_snr = int(config["model_snr_db"])
    output = resolve_run_root(config, repository_root) / "measurements" / f"snr_{model_snr}" / "awgn"
    count = int(config["awgn_trials_per_sample"])
    expected = int(config["sample_count"]) * count
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "completed" and _line_count(output / "records.jsonl") == expected:
            return output
    samples = _samples(config, repository_root)
    lower, upper = map(float, _at_snr(config["curve_esnr_db"], model_snr))
    trials = []
    for sample_index, sample in enumerate(samples):
        for local_trial in range(count):
            seeds = np.random.SeedSequence(
                [int(config["seed"]) + 70_000, model_snr, sample_index, local_trial]
            ).generate_state(3)
            snr_db = float(np.random.default_rng(int(seeds[0])).uniform(lower - 1, upper + 1))
            trials.append(
                TrialContext(
                    trial_id=sample_index * count + local_trial,
                    sample_id=sample,
                    condition_id="AWGN/AWGN",
                    base_seed=int(config["seed"]) + 70_000,
                    channel_seed=int(seeds[1]),
                    noise_seed=int(seeds[2]),
                    transform_seed=int(config["seed"]) + 70_000,
                    metadata={
                        "model_snr_db": model_snr,
                        "channel": "AWGN",
                        "waveform": "AWGN",
                        "sample_index": sample_index,
                        "local_trial": local_trial,
                        "snr_db": snr_db,
                    },
                )
            )
    store = JsonlRunStore(output)
    store.write_config(
        {
            "baseline": "direct ADJSCC feedback-symbol complex AWGN",
            "model_snr_db": model_snr,
            "samples": len(samples),
            "trials_per_sample": count,
            "seed": int(config["seed"]) + 70_000,
        }
    )
    store.write_manifest({"status": "running", "started_unix": time.time()})
    run_study(
        [(trials, SemanticAWGNWaveform(), SimulationTransport(AWGNChannel(0.0)), Receiver())],
        task=_task(config),
        model=_model(config, repository_root),
        store=store,
        metric_names=("nmse", "esnr"),
        device=config["device"],
        batch_size=int(config["batch_size"]),
    )
    records = _line_count(output / "records.jsonl")
    if records != expected:
        raise RuntimeError(f"incomplete AWGN stage: {records}/{expected}")
    store.write_manifest(
        {
            "status": "completed",
            "completed_unix": time.time(),
            "records": records,
            "model_snr_db": model_snr,
        }
    )
    return output
