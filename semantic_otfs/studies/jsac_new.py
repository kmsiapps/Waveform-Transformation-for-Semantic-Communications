"""Fresh, paired TR 38.901 benchmark used by the revised JSAC figures.

The study deliberately keeps one simple estimand: a user is drawn uniformly
from the eight configured channel environments. Every environment contributes
the same number of realizations, and all waveforms share realization/noise
seeds so that pre-specified waveform differences are paired.
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

from semantic_otfs.channels import ScenarioChannel, TDLCDLChannel
from semantic_otfs.channels.impairments import validate_legacy_phy
from semantic_otfs.models import SemanticImageCodec
from semantic_otfs.receiver import Receiver
from semantic_otfs.runner import run_study
from semantic_otfs.store import JsonlRunStore
from semantic_otfs.tasks import ImageReconstructionTask
from semantic_otfs.transports import SimulationTransport
from semantic_otfs.types import EncodedPayload, TrialContext
from semantic_otfs.waveforms import FramedMIMOWaveform


MECHANISM_WAVEFORMS = ("raw", "D", "P", "U", "UP", "DUP")
WAVEFORMS = (*MECHANISM_WAVEFORMS, "DFT-S-OFDM")
CHANNELS = ("TDL-A", "TDL-B", "TDL-C", "TDL-D", "TDL-E", "UMi", "UMa", "RMa")
EQUALIZERS = ("ZF", "MMSE")


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {
        "run_root",
        "image",
        "kodak_dir",
        "model_snr_db",
        "single_trials_per_channel",
        "kodak_trials_per_image_channel",
        "scs_khz",
        "snr_db",
        "batch_size",
        "seed",
        "bootstrap_repetitions",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"missing JSAC study settings: {sorted(missing)}")
    if tuple(config.get("channels", CHANNELS)) != CHANNELS:
        raise ValueError(f"channels must remain the pre-registered mixture {CHANNELS}")
    selected_waveforms = tuple(config.get("waveforms", WAVEFORMS))
    unknown_waveforms = set(selected_waveforms) - set(WAVEFORMS)
    if not selected_waveforms or unknown_waveforms:
        raise ValueError(
            f"waveforms must be a non-empty subset of {WAVEFORMS}; "
            f"unknown={sorted(unknown_waveforms)}"
        )
    config["config_path"] = str(path)
    config["channels"] = list(CHANNELS)
    config["waveforms"] = list(selected_waveforms)
    config["equalizers"] = list(EQUALIZERS)
    config["run_root"] = str(config["run_root"])
    config["device"] = str(config.get("device", "cuda:0"))
    if "tdl_delay_spread_ns" in config:
        delay_spread_ns = float(config["tdl_delay_spread_ns"])
        if not np.isfinite(delay_spread_ns) or delay_spread_ns <= 0.0:
            raise ValueError("tdl_delay_spread_ns must be a positive finite value")
        config["tdl_delay_spread_ns"] = delay_spread_ns
    legacy_phy = validate_legacy_phy(config.get("legacy_phy"))
    if legacy_phy is not None:
        config["legacy_phy"] = legacy_phy
    else:
        config.pop("legacy_phy", None)
    return config


def resolve_run_root(config: dict, repository_root: str | Path) -> Path:
    path = Path(config["run_root"])
    if not path.is_absolute():
        path = Path(repository_root) / path
    return path.resolve()


def build_channel(
    name: str,
    device: str,
    generation_device: str | None = None,
    generation_batch_size: int = 512,
    legacy_phy: dict | None = None,
    tdl_delay_spread_ns: float = 100.0,
):
    common = dict(
        carrier_frequency_hz=2.2e9,
        num_rx_ant=2,
        num_tx_ant=2,
        device=device,
        generation_device=generation_device,
        generation_batch_size=generation_batch_size,
        time_impairments=legacy_phy,
        add_time_domain_awgn=legacy_phy is None,
    )
    normalized = name.upper()
    if normalized in {"UMI", "UMA", "RMA"}:
        return ScenarioChannel(name, **common)
    family, profile = normalized.split("-", 1)
    return TDLCDLChannel(
        family=family,
        profile=profile,
        delay_spread_s=float(tdl_delay_spread_ns) * 1e-9,
        **common,
    )


def _receiver_config(config: dict) -> dict:
    output = {}
    if "cfo_refinement" in config:
        output["cfo_refinement"] = bool(config["cfo_refinement"])
    legacy = config.get("legacy_phy")
    if legacy is not None:
        output["resource_grid_noise"] = {
            "kind": "legacy_fsn",
            "alpha": float(legacy["fsn_alpha"]),
            "f0": float(legacy["fsn_f0"]),
        }
    return output


def _seed_triplet(base_seed: int, channel_index: int, trial_index: int):
    return np.random.SeedSequence(
        [int(base_seed), int(channel_index), int(trial_index)]
    ).generate_state(3)


def _input_snr(config: dict, equalizer: str, channel_index: int, trial_index: int):
    interval = config["snr_db"][str(equalizer).upper()]
    seed = _seed_triplet(config["seed"], channel_index, trial_index)[0]
    return float(np.random.default_rng(int(seed)).uniform(*interval))


def _single_trials(config, image, channel, channel_index, waveform, equalizer, scs_khz):
    output = []
    count = int(config["single_trials_per_channel"])
    for trial_index in range(count):
        seeds = _seed_triplet(config["seed"], channel_index, trial_index)
        output.append(
            TrialContext(
                trial_id=trial_index,
                sample_id=str(image),
                condition_id=f"{channel}/{waveform}",
                base_seed=int(config["seed"]),
                channel_seed=int(seeds[1]),
                noise_seed=int(seeds[2]),
                transform_seed=int(config["seed"]),
                metadata={
                    "channel": channel,
                    "waveform": waveform,
                    "equalizer": equalizer,
                    "scs_khz": int(scs_khz),
                    "mixture_probability": 1.0 / len(CHANNELS),
                    "snr_db": _input_snr(config, equalizer, channel_index, trial_index),
                },
            )
        )
    return output


def _kodak_trials(config, images, channel, channel_index, waveform, equalizer):
    output = []
    per_image = int(config["kodak_trials_per_image_channel"])
    for image_index, image in enumerate(images):
        for local_trial in range(per_image):
            seeds = _seed_triplet(config["seed"] + 10_000, channel_index, local_trial)
            trial_id = image_index * per_image + local_trial
            output.append(
                TrialContext(
                    trial_id=trial_id,
                    sample_id=str(image),
                    condition_id=f"{channel}/{waveform}",
                    base_seed=int(config["seed"]),
                    channel_seed=int(seeds[1]),
                    noise_seed=int(seeds[2]),
                    transform_seed=int(config["seed"]),
                    metadata={
                        "channel": channel,
                        "waveform": waveform,
                        "equalizer": equalizer,
                        "scs_khz": 15,
                        "image_index": image_index,
                        "local_trial": local_trial,
                        "mixture_probability": 1.0 / len(CHANNELS),
                        "snr_db": _input_snr(
                            config, equalizer, channel_index, local_trial + 10_000
                        ),
                    },
                )
            )
    return output


def _conditions(
    config,
    repository_root,
    equalizer,
    stage,
    scs_khz,
    channel_names=None,
):
    task = ImageReconstructionTask(image_root=repository_root)
    selected_names = tuple(channel_names or CHANNELS)
    unknown = set(selected_names) - set(CHANNELS)
    if unknown:
        raise ValueError(f"unknown channel names: {sorted(unknown)}")
    channels = [
        build_channel(
            name,
            config["device"],
            config.get("channel_generation_device"),
            int(config.get("channel_generation_batch_size", 512)),
            config.get("legacy_phy"),
            float(config.get("tdl_delay_spread_ns", 100.0)),
        )
        for name in selected_names
    ]
    if stage == "single":
        image = config["image"]
        trial_builder = lambda name, index, waveform: _single_trials(
            config, image, name, index, waveform, equalizer, scs_khz
        )
    elif stage == "kodak":
        image_dir = Path(repository_root) / config["kodak_dir"]
        images = [str(path.relative_to(repository_root)) for path in sorted(image_dir.glob("*.png"))]
        if len(images) != 24:
            raise RuntimeError(f"expected 24 Kodak images, found {len(images)} in {image_dir}")
        trial_builder = lambda name, index, waveform: _kodak_trials(
            config, images, name, index, waveform, equalizer
        )
    else:
        raise ValueError("stage must be single or kodak")

    conditions = []
    for channel_name, channel in zip(selected_names, channels, strict=True):
        channel_index = CHANNELS.index(channel_name)
        for waveform_name in config["waveforms"]:
            waveform = FramedMIMOWaveform(
                waveform_name,
                model_snr_db=int(config["model_snr_db"]),
                scs_khz=int(scs_khz),
            )
            conditions.append(
                (
                    trial_builder(channel_name, channel_index, waveform_name),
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
    return task, conditions


def run_measurement_stage(
    config: dict,
    repository_root: str | Path,
    equalizer: str,
    stage: str,
    scs_khz: int,
    channel_names=None,
    shard_id: str | None = None,
):
    equalizer = str(equalizer).upper()
    if equalizer not in EQUALIZERS:
        raise ValueError(f"equalizer must be one of {EQUALIZERS}")
    repository_root = Path(repository_root).resolve()
    run_root = resolve_run_root(config, repository_root)
    stage_name = "single" if stage == "single" and int(scs_khz) == 15 else f"scs_{int(scs_khz)}khz"
    if stage == "kodak":
        stage_name = "kodak"
    output_root = run_root / "measurements"
    if shard_id is not None:
        output_root = output_root / "_shards" / str(shard_id)
    output = output_root / stage_name / equalizer
    store = JsonlRunStore(output)
    stored_config = {
        **config,
        "stage": stage_name,
        "equalizer": equalizer,
        "scs_khz_active": int(scs_khz),
        "channel_names_active": list(channel_names or CHANNELS),
        "shard_id": shard_id,
    }
    store.write_config(stored_config)
    task, conditions = _conditions(
        config,
        repository_root,
        equalizer,
        stage,
        int(scs_khz),
        channel_names=channel_names,
    )
    model = SemanticImageCodec(
        int(config["model_snr_db"]), checkpoint_root=repository_root / "logs"
    )
    store.write_manifest({"status": "running", "started_unix": time.time()})
    run_study(
        conditions,
        task=task,
        model=model,
        store=store,
        device=config["device"],
        batch_size=int(config["batch_size"]),
    )
    store.write_manifest(
        {
            "status": "completed",
            "completed_unix": time.time(),
            "channels": list(CHANNELS),
            "waveforms": list(config["waveforms"]),
            "equalizer": equalizer,
            "scs_khz": int(scs_khz),
            "channel_names": list(channel_names or CHANNELS),
            "shard_id": shard_id,
        }
    )
    return output


def run_shard(
    config: dict,
    repository_root: str | Path,
    lane: str,
    shard_index: int,
):
    """Run one channel shard of a four-GPU lane.

    Eight shards are used per lane, one per channel. The ZF lane owns the
    30-kHz study and the MMSE lane owns the 60-kHz ZF study. This keeps both
    lanes equal in size while preserving the paper's equalizer definitions.
    """

    lane = str(lane).upper()
    shard_index = int(shard_index)
    if lane not in EQUALIZERS:
        raise ValueError(f"lane must be one of {EQUALIZERS}")
    if shard_index < 0 or shard_index >= len(CHANNELS):
        raise ValueError(f"shard_index must be in [0, {len(CHANNELS) - 1}]")
    channel_names = (CHANNELS[shard_index],)
    shard_id = f"{lane.lower()}_{shard_index}"
    run_measurement_stage(
        config,
        repository_root,
        lane,
        "single",
        15,
        channel_names=channel_names,
        shard_id=shard_id,
    )
    run_measurement_stage(
        config,
        repository_root,
        lane,
        "kodak",
        15,
        channel_names=channel_names,
        shard_id=shard_id,
    )
    scs_khz = 30 if lane == "ZF" else 60
    run_measurement_stage(
        config,
        repository_root,
        "ZF",
        "single",
        scs_khz,
        channel_names=channel_names,
        shard_id=shard_id,
    )


def _merge_stage(config, repository_root, lane, stage_name, equalizer):
    repository_root = Path(repository_root).resolve()
    run_root = resolve_run_root(config, repository_root)
    output = run_root / "measurements" / stage_name / equalizer
    output.mkdir(parents=True, exist_ok=True)
    if stage_name == "kodak":
        expected_per_channel = (
            len(config["waveforms"])
            * 24
            * int(config["kodak_trials_per_image_channel"])
        )
    else:
        expected_per_channel = (
            len(config["waveforms"]) * int(config["single_trials_per_channel"])
        )

    temporary = output / "records.jsonl.tmp"
    total = 0
    with temporary.open("w", encoding="utf-8") as destination:
        for shard_index, channel_name in enumerate(CHANNELS):
            source = (
                run_root
                / "measurements"
                / "_shards"
                / f"{lane.lower()}_{shard_index}"
                / stage_name
                / equalizer
                / "records.jsonl"
            )
            if not source.is_file():
                raise RuntimeError(f"missing completed shard journal: {source}")
            count = 0
            seen = set()
            with source.open("r", encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    condition = str(record["condition_id"])
                    if condition.split("/", 1)[0] != channel_name:
                        raise RuntimeError(
                            f"{source} contains another channel: {condition}"
                        )
                    key = (condition, int(record["trial_id"]))
                    if key in seen:
                        raise RuntimeError(f"duplicate trial in {source}: {key}")
                    seen.add(key)
                    destination.write(line if line.endswith("\n") else line + "\n")
                    count += 1
            if count != expected_per_channel:
                raise RuntimeError(
                    f"incomplete shard {source}: {count}/{expected_per_channel}"
                )
            total += count
    temporary.replace(output / "records.jsonl")
    store = JsonlRunStore(output)
    store.write_config(
        {
            **config,
            "stage": stage_name,
            "equalizer": equalizer,
            "merged_from_lane": lane,
            "parallel_shards": len(CHANNELS),
        }
    )
    store.write_manifest(
        {
            "status": "completed",
            "completed_unix": time.time(),
            "channels": list(CHANNELS),
            "waveforms": list(config["waveforms"]),
            "equalizer": equalizer,
            "stage": stage_name,
            "records": total,
            "parallel_shards": len(CHANNELS),
        }
    )
    store.finalize()
    return output


def merge_shards(config: dict, repository_root: str | Path):
    """Validate and atomically merge all sixteen channel-shard journals."""

    specs = (
        ("ZF", "single", "ZF"),
        ("MMSE", "single", "MMSE"),
        ("ZF", "kodak", "ZF"),
        ("MMSE", "kodak", "MMSE"),
        ("ZF", "scs_30khz", "ZF"),
        ("MMSE", "scs_60khz", "ZF"),
    )
    return [
        _merge_stage(config, repository_root, lane, stage, equalizer)
        for lane, stage, equalizer in specs
    ]


def benchmark_waveform_complexity(config: dict, repository_root: str | Path):
    """Measure complete waveform-side Tx/Rx time, excluding common stages."""
    run_root = resolve_run_root(config, repository_root)
    output = run_root / "analysis" / "complexity.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(config["seed"]))
    values = (
        rng.standard_normal(16_384) + 1j * rng.standard_normal(16_384)
    ).astype(np.complex64)
    payload = EncodedPayload(values)
    context = TrialContext(
        0,
        "complexity",
        "complexity",
        int(config["seed"]),
        int(config["seed"]) + 1,
        int(config["seed"]) + 2,
        int(config["seed"]) + 3,
    )
    rows = []
    repeats = int(config.get("complexity_repetitions", 100))
    warmup = int(config.get("complexity_warmup", 10))
    benchmark_names = tuple(
        dict.fromkeys(
            (
                *config.get("waveforms", MECHANISM_WAVEFORMS),
                "DFT-S-OFDM",
                "Tx-WOLA OFDM",
                "Tx-f-OFDM",
            )
        )
    )
    waveforms = {
        name: FramedMIMOWaveform(name, int(config["model_snr_db"]), 15)
        for name in benchmark_names
    }
    frames = {
        name: waveform.transmit(payload, context)
        for name, waveform in waveforms.items()
    }
    for _ in range(warmup):
        for name in benchmark_names:
            waveform = waveforms[name]
            frame = waveform.transmit(payload, context)
            waveform.recover_equalized_grid(frame.resource_grid, frame, context)
            frames[name] = frame

    # Interleave configurations in a different order in every repetition so
    # that CPU-frequency drift and transient system load are shared across all
    # waveform measurements instead of being confounded with a fixed order.
    timing_rng = np.random.default_rng(int(config["seed"]) + 91_337)
    tx_samples = {name: [] for name in benchmark_names}
    rx_samples = {name: [] for name in benchmark_names}
    for _ in range(repeats):
        for name in timing_rng.permutation(benchmark_names):
            waveform = waveforms[name]
            start = time.perf_counter_ns()
            frame = waveform.transmit(payload, context)
            tx_samples[name].append((time.perf_counter_ns() - start) / 1e6)
            start = time.perf_counter_ns()
            waveform.recover_equalized_grid(frame.resource_grid, frame, context)
            rx_samples[name].append((time.perf_counter_ns() - start) / 1e6)
            frames[name] = frame

    for name in benchmark_names:
        tx_values = np.asarray(tx_samples[name], dtype=np.float64)
        rx_values = np.asarray(rx_samples[name], dtype=np.float64)
        rows.append(
            {
                "waveform": "OFDM" if name == "raw" else name,
                "preset": name,
                "tx_mean_ms": float(np.mean(tx_values)),
                "tx_std_ms": float(np.std(tx_values, ddof=1)),
                "tx_median_ms": float(np.median(tx_values)),
                "rx_mean_ms": float(np.mean(rx_values)),
                "rx_std_ms": float(np.std(rx_values, ddof=1)),
                "rx_median_ms": float(np.median(rx_values)),
                "total_mean_ms": float(np.mean(tx_values) + np.mean(rx_values)),
                "payload_symbols": int(values.size),
                "repetitions": repeats,
            }
        )
    baseline = rows[0]
    for row in rows:
        row["tx_vs_ofdm"] = row["tx_mean_ms"] / max(
            baseline["tx_mean_ms"], 1e-12
        )
        row["rx_vs_ofdm"] = row["rx_mean_ms"] / max(
            baseline["rx_mean_ms"], 1e-12
        )
        row["total_vs_ofdm"] = row["total_mean_ms"] / max(
            baseline["total_mean_ms"], 1e-12
        )
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    latex = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Waveform & Tx (ms) & Rx (ms) & Total (ms) & vs. OFDM \\ \midrule",
    ]
    latex.extend(
        f"{row['waveform']} & {row['tx_mean_ms']:.3f} & {row['rx_mean_ms']:.3f} "
        f"& {row['total_mean_ms']:.3f} & ${row['total_vs_ofdm']:.2f}\\times$ \\\\"
        for row in rows
    )
    latex.extend([r"\bottomrule", r"\end{tabular}"])
    output.with_suffix(".tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    markdown = [
        "# Waveform complexity benchmark",
        "",
        f"Mean wall-clock latency over {repeats} repetitions for a "
        f"{values.size:,}-complex-symbol payload after {warmup} warm-up runs.",
        "",
        "| Waveform | Tx (ms) | Rx (ms) | Total (ms) | Total / OFDM |",
        "|---|---:|---:|---:|---:|",
    ]
    markdown.extend(
        f"| {row['waveform']} | {row['tx_mean_ms']:.3f} | "
        f"{row['rx_mean_ms']:.3f} | {row['total_mean_ms']:.3f} | "
        f"{row['total_vs_ofdm']:.2f}x |"
        for row in rows
    )
    markdown.extend(
        [
            "",
            "Tx includes symbol processing, grid insertion, OFDM modulation, "
            "and Tx windowing/filtering where applicable. Rx includes payload "
            "extraction and the inverse transform from an equalized grid. The "
            "semantic model, channel, synchronization, channel estimation, and "
            "equalization are excluded because they are common stages.",
            "",
            "The configurations are interleaved in randomized order during "
            "timing so that order-dependent CPU effects are shared across "
            "waveforms.",
        ]
    )
    output.with_suffix(".md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    return output


def initialize_run(config: dict, repository_root: str | Path):
    run_root = resolve_run_root(config, repository_root)
    for name in ("measurements", "analysis", "figures", "logs", "status"):
        (run_root / name).mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "initialized",
        "estimand": "uniform mixture of eight 3GPP TR 38.901 environments",
        "channels": list(CHANNELS),
        "waveforms": list(config["waveforms"]),
        "equalizers": list(EQUALIZERS),
        "paired_randomness": True,
        "config": config,
    }
    path = run_root / "study_manifest.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("config") != config:
            raise RuntimeError(
                f"run configuration changed after initialization: {path}"
            )
    else:
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(path)
    from semantic_otfs.files import sha256

    source_paths = sorted((Path(repository_root) / "semantic_otfs").glob("**/*.py"))
    source_paths.extend(sorted((Path(repository_root) / "models" / "SemELIC").glob("**/*.py")))
    source_paths.extend(
        Path(repository_root) / name
        for name in (
            Path(config["config_path"]).relative_to(repository_root).as_posix(),
            "scripts/run_jsac_new.py",
            "scripts/check_jsac_new_status.py",
            "scripts/launch_jsac_new.sh",
        )
    )
    experiment = "imgnt_10dB_o25" if int(config["model_snr_db"]) == 10 else "imgnt_0dB_o25"
    checkpoint_dir = Path(repository_root) / "logs" / experiment
    source_paths.append(checkpoint_dir / "config.yaml")
    source_paths.extend(sorted(checkpoint_dir.glob("best_ckpt*"))[-1:])
    code_manifest = [
        {
            "path": source.relative_to(repository_root).as_posix(),
            "size_bytes": source.stat().st_size,
            "sha256": sha256(source),
        }
        for source in source_paths
        if source.is_file()
    ]
    code_path = run_root / "code_manifest.json"
    if code_path.exists():
        previous = json.loads(code_path.read_text(encoding="utf-8"))
        if previous != code_manifest:
            raise RuntimeError(
                "source/checkpoint hashes changed; use a new run_root instead of mixing code versions"
            )
    else:
        code_temporary = code_path.with_suffix(".json.tmp")
        code_temporary.write_text(
            json.dumps(code_manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        code_temporary.replace(code_path)
    return run_root


def validate_environment(config: dict, repository_root: str | Path) -> dict:
    """Read-only launch checks; this does not generate a channel or run a model."""
    repository_root = Path(repository_root).resolve()
    representative = repository_root / config["image"]
    if not representative.is_file():
        raise FileNotFoundError(representative)
    images = sorted((repository_root / config["kodak_dir"]).glob("*.png"))
    if len(images) != 24:
        raise RuntimeError(f"expected 24 Kodak images, found {len(images)}")
    from PIL import Image

    bad_sizes = [str(path) for path in images if Image.open(path).size != (256, 256)]
    if bad_sizes:
        raise RuntimeError(f"Kodak images must be 256x256: {bad_sizes}")

    experiment = "imgnt_10dB_o25" if int(config["model_snr_db"]) == 10 else "imgnt_0dB_o25"
    checkpoint_dir = repository_root / "logs" / experiment
    checkpoints = sorted(checkpoint_dir.glob("best_ckpt*")) or sorted(
        checkpoint_dir.glob("latest_ckpt*")
    )
    if not checkpoints or not (checkpoint_dir / "config.yaml").is_file():
        raise FileNotFoundError(f"semantic codec checkpoint incomplete: {checkpoint_dir}")

    import pandas
    import scipy
    import skimage
    import torch
    import sionna
    from sionna.phy.channel.tr38901 import RMa, TDL, UMa, UMi
    from models.SemELIC.model import SemELIC_dec, SemELIC_enc

    del RMa, TDL, UMa, UMi, SemELIC_dec, SemELIC_enc
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        raise RuntimeError(
            f"physical GPUs 2 and 3 are required; PyTorch sees {torch.cuda.device_count()} GPUs"
        )
    free_bytes = shutil.disk_usage(repository_root).free
    if free_bytes < 10 * 1024**3:
        raise RuntimeError(f"at least 10 GiB free disk space is required; found {free_bytes / 1024**3:.1f} GiB")
    return {
        "status": "passed",
        "simulation_started": False,
        "torch": torch.__version__,
        "sionna": sionna.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "skimage": skimage.__version__,
        "cuda_devices": torch.cuda.device_count(),
        "checkpoint": str(checkpoints[-1]),
        "kodak_images": len(images),
        "free_disk_gib": round(free_bytes / 1024**3, 1),
    }
