"""Paired multi-image JSAC benchmark across SNR, equalizer, SCS, and channel."""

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
from semantic_otfs.models import SemanticImageCodec
from semantic_otfs.receiver import Receiver
from semantic_otfs.runner import run_study
from semantic_otfs.store import JsonlRunStore
from semantic_otfs.tasks import ImageReconstructionTask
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


MODEL_EXPERIMENTS = {
    0: "imgnt_0dB_o25",
    10: "imgnt_10dB_o25",
    20: "imgnt_20dB_o25",
}
REQUIRED = {
    "run_root",
    "kodak_dir",
    "model_snr_db",
    "scs_khz",
    "trials_per_image_channel_scs",
    "awgn_trials_per_image",
    "snr_db",
    "target_esnr_db",
    "curve_esnr_db",
    "local_linear_bandwidth_db",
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


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = REQUIRED - set(config)
    if missing:
        raise ValueError(f"missing multi-image settings: {sorted(missing)}")
    model_snrs = tuple(int(value) for value in config["model_snr_db"])
    if model_snrs != (0, 10, 20):
        raise ValueError("model_snr_db must be [0, 10, 20]")
    scs_values = tuple(int(value) for value in config["scs_khz"])
    if scs_values != (15, 30, 60):
        raise ValueError("scs_khz must be [15, 30, 60]")
    if tuple(config.get("channels", CHANNELS)) != CHANNELS:
        raise ValueError(f"channels must be {CHANNELS}")
    if tuple(config.get("waveforms", WAVEFORMS)) != WAVEFORMS:
        raise ValueError(f"waveforms must be {WAVEFORMS}")
    for model_snr in model_snrs:
        intervals = _at_snr(config["snr_db"], model_snr)
        for equalizer in EQUALIZERS:
            interval = intervals[equalizer]
            if len(interval) != 2 or float(interval[0]) >= float(interval[1]):
                raise ValueError(f"invalid {model_snr}/{equalizer} SNR range: {interval}")
        for name in ("target_esnr_db", "curve_esnr_db"):
            interval = _at_snr(config[name], model_snr)
            if len(interval) != 2 or float(interval[0]) >= float(interval[1]):
                raise ValueError(f"invalid {model_snr}/{name}: {interval}")
    if int(config["trials_per_image_channel_scs"]) < 1:
        raise ValueError("trials_per_image_channel_scs must be positive")
    if int(config["awgn_trials_per_image"]) < 3:
        raise ValueError("awgn_trials_per_image must be at least three")
    if int(config["parallel_workers"]) < 1:
        raise ValueError("parallel_workers must be positive")
    config.update(
        {
            "config_path": str(path),
            "model_snr_db": list(model_snrs),
            "scs_khz": list(scs_values),
            "channels": list(CHANNELS),
            "waveforms": list(WAVEFORMS),
            "equalizers": list(EQUALIZERS),
            "run_root": str(config["run_root"]),
            "device": str(config.get("device", "cuda:0")),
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
    path = Path(config["run_root"])
    if not path.is_absolute():
        path = Path(repository_root) / path
    return path.resolve()


def _images(config: dict, repository_root: Path) -> list[str]:
    directory = repository_root / config["kodak_dir"]
    images = [str(path.relative_to(repository_root)) for path in sorted(directory.glob("*.png"))]
    if len(images) != 24:
        raise RuntimeError(f"expected 24 Kodak images, found {len(images)} in {directory}")
    return images


def validate_environment(config: dict, repository_root: str | Path) -> dict:
    repository_root = Path(repository_root).resolve()
    images = _images(config, repository_root)
    from PIL import Image

    bad = [name for name in images if Image.open(repository_root / name).size != (256, 256)]
    if bad:
        raise RuntimeError(f"Kodak images must be 256x256: {bad}")
    checkpoints = {}
    for model_snr, experiment in MODEL_EXPERIMENTS.items():
        directory = repository_root / "logs" / experiment
        candidates = sorted(directory.glob("best_ckpt*")) or sorted(directory.glob("latest_ckpt*"))
        if not candidates or not (directory / "config.yaml").is_file():
            raise FileNotFoundError(f"checkpoint incomplete: {directory}")
        model_config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
        trained = int(model_config["model_params"]["snrdB"])
        if trained != model_snr:
            raise RuntimeError(f"checkpoint SNR mismatch: {directory}: {trained}/{model_snr}")
        checkpoints[str(model_snr)] = {
            "path": str(candidates[-1]),
            "sha256": sha256(candidates[-1]),
        }

    import torch
    import sionna

    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        raise RuntimeError(f"four GPUs are required; PyTorch sees {torch.cuda.device_count()}")
    free_bytes = shutil.disk_usage(repository_root).free
    if free_bytes < 20 * 1024**3:
        raise RuntimeError(f"at least 20 GiB free disk is required; found {free_bytes / 1024**3:.1f} GiB")
    observations = (
        len(config["model_snr_db"])
        * len(EQUALIZERS)
        * len(config["scs_khz"])
        * len(CHANNELS)
        * len(WAVEFORMS)
        * len(images)
        * int(config["trials_per_image_channel_scs"])
    )
    return {
        "status": "passed",
        "simulation_started": False,
        "observations": observations,
        "images": len(images),
        "torch": torch.__version__,
        "sionna": sionna.__version__,
        "cuda_devices": torch.cuda.device_count(),
        "free_disk_gib": round(free_bytes / 1024**3, 1),
        "checkpoints": checkpoints,
    }


def initialize_run(config: dict, repository_root: str | Path) -> Path:
    repository_root = Path(repository_root).resolve()
    run_root = resolve_run_root(config, repository_root)
    for name in ("measurements", "analysis", "figures", "logs", "status"):
        (run_root / name).mkdir(parents=True, exist_ok=True)
    # JSON object keys are strings, while YAML accepts integer keys for the
    # model-SNR maps. Canonicalize once so a second invocation is a true
    # idempotence check rather than an int-key/string-key false positive.
    canonical_config = json.loads(json.dumps(config, sort_keys=True))
    manifest = {
        "status": "initialized",
        "estimand": (
            "fixed equal-weight Kodak average under uniform TR 38.901 environment "
            "and subcarrier spacing, with new channel realizations"
        ),
        "paired_randomness": True,
        "bootstrap_unit": "channel realization within fixed image/channel/SCS strata",
        "config": canonical_config,
    }
    manifest_path = run_root / "study_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("config") != canonical_config:
            raise RuntimeError(f"configuration changed after initialization: {manifest_path}")
        previous["estimand"] = manifest["estimand"]
        previous["bootstrap_unit"] = manifest["bootstrap_unit"]
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(previous, indent=2, sort_keys=True), encoding="utf-8"
        )
        temporary.replace(manifest_path)
    else:
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(manifest_path)

    source_paths = sorted((repository_root / "semantic_otfs").glob("**/*.py"))
    source_paths.extend(sorted((repository_root / "models" / "SemELIC").glob("**/*.py")))
    for relative in (
        Path(config["config_path"]).relative_to(repository_root),
        Path("scripts/run_jsac_multi_image.py"),
        Path("scripts/jsac_minor_receiver.py"),
        Path("scripts/launch_jsac_multi_image.sh"),
        Path("scripts/check_jsac_multi_image_status.py"),
        Path("scripts/analysis/plot_usrp_jsac_curve.py"),
    ):
        source_paths.append(repository_root / relative)
    for experiment in MODEL_EXPERIMENTS.values():
        directory = repository_root / "logs" / experiment
        source_paths.append(directory / "config.yaml")
        source_paths.extend((sorted(directory.glob("best_ckpt*")) or sorted(directory.glob("latest_ckpt*")))[-1:])
    code_manifest = [
        {
            "path": path.relative_to(repository_root).as_posix(),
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


def _seed_triplet(base_seed: int, channel_index: int, image_index: int, local_trial: int):
    return np.random.SeedSequence(
        [int(base_seed), int(channel_index), int(image_index), int(local_trial)]
    ).generate_state(3)


def _input_snr(
    config: dict,
    model_snr_db: int,
    equalizer: str,
    channel_index: int,
    image_index: int,
    local_trial: int,
) -> float:
    interval = _at_snr(config["snr_db"], model_snr_db)[equalizer]
    seed = _seed_triplet(
        int(config["seed"]) + 50_000,
        channel_index,
        image_index,
        local_trial,
    )[0]
    return float(np.random.default_rng(int(seed)).uniform(*map(float, interval)))


def _trials(
    config: dict,
    images: list[str],
    model_snr_db: int,
    equalizer: str,
    scs_khz: int,
    channel: str,
    channel_index: int,
    waveform: str,
) -> list[TrialContext]:
    count = int(config["trials_per_image_channel_scs"])
    output = []
    for image_index, image in enumerate(images):
        for local_trial in range(count):
            seeds = _seed_triplet(
                int(config["seed"]), channel_index, image_index, local_trial
            )
            output.append(
                TrialContext(
                    trial_id=image_index * count + local_trial,
                    sample_id=image,
                    condition_id=f"{channel}/{waveform}",
                    base_seed=int(config["seed"]),
                    channel_seed=int(seeds[1]),
                    noise_seed=int(seeds[2]),
                    transform_seed=int(config["seed"]),
                    metadata={
                        "model_snr_db": int(model_snr_db),
                        "channel": channel,
                        "waveform": waveform,
                        "equalizer": equalizer,
                        "scs_khz": int(scs_khz),
                        "image_index": image_index,
                        "local_trial": local_trial,
                        "snr_db": _input_snr(
                            config,
                            model_snr_db,
                            equalizer,
                            channel_index,
                            image_index,
                            local_trial,
                        ),
                    },
                )
            )
    return output


def _cell_root(
    config: dict,
    repository_root: Path,
    model_snr_db: int,
    equalizer: str,
    scs_khz: int,
    channel_index: int,
) -> Path:
    channel = CHANNELS[int(channel_index)]
    return (
        resolve_run_root(config, repository_root)
        / "measurements"
        / "_cells"
        / f"snr_{int(model_snr_db)}"
        / str(equalizer).upper()
        / f"scs_{int(scs_khz)}khz"
        / f"channel_{int(channel_index)}_{channel}"
    )


def _line_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def run_cell(
    config: dict,
    repository_root: str | Path,
    model_snr_db: int,
    equalizer: str,
    scs_khz: int,
    channel_index: int,
) -> Path:
    repository_root = Path(repository_root).resolve()
    model_snr_db = int(model_snr_db)
    equalizer = str(equalizer).upper()
    scs_khz = int(scs_khz)
    channel_index = int(channel_index)
    if model_snr_db not in MODEL_EXPERIMENTS:
        raise ValueError(f"unsupported model SNR: {model_snr_db}")
    if equalizer not in EQUALIZERS or scs_khz not in config["scs_khz"]:
        raise ValueError(f"invalid cell: {model_snr_db}/{equalizer}/{scs_khz}")
    if not 0 <= channel_index < len(CHANNELS):
        raise ValueError(f"invalid channel index: {channel_index}")
    output = _cell_root(
        config, repository_root, model_snr_db, equalizer, scs_khz, channel_index
    )
    expected = (
        len(WAVEFORMS)
        * 24
        * int(config["trials_per_image_channel_scs"])
    )
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "completed" and _line_count(output / "records.jsonl") == expected:
            return output

    channel_name = CHANNELS[channel_index]
    images = _images(config, repository_root)
    channel = build_channel(
        channel_name,
        config["device"],
        config.get("channel_generation_device", config["device"]),
        int(config.get("channel_generation_batch_size", 512)),
        config.get("legacy_phy"),
        float(config["tdl_delay_spread_ns"]),
    )
    task = ImageReconstructionTask(image_root=repository_root)
    conditions = []
    for waveform_name in WAVEFORMS:
        waveform = FramedMIMOWaveform(
            waveform_name, model_snr_db=model_snr_db, scs_khz=scs_khz
        )
        conditions.append(
            (
                _trials(
                    config,
                    images,
                    model_snr_db,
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
            "model_snr_db_active": model_snr_db,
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
        model=SemanticImageCodec(model_snr_db, checkpoint_root=repository_root / "logs"),
        store=store,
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
            "model_snr_db": model_snr_db,
            "equalizer": equalizer,
            "scs_khz": scs_khz,
            "channel": channel_name,
        }
    )
    return output


def jobs(config: dict) -> list[tuple[int, str, int]]:
    values = [
        (int(model_snr), equalizer, channel_index)
        for model_snr in config["model_snr_db"]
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
    for model_snr, equalizer, channel_index in jobs(config)[worker_index::worker_count]:
        for scs_khz in config["scs_khz"]:
            run_cell(
                config,
                repository_root,
                model_snr,
                equalizer,
                scs_khz,
                channel_index,
            )


def _merged_root(
    config: dict,
    repository_root: Path,
    model_snr: int,
    equalizer: str,
    scs_khz: int,
) -> Path:
    return (
        resolve_run_root(config, repository_root)
        / "measurements"
        / f"snr_{int(model_snr)}"
        / f"scs_{int(scs_khz)}khz"
        / str(equalizer).upper()
    )


def merge(config: dict, repository_root: str | Path) -> None:
    repository_root = Path(repository_root).resolve()
    expected_cell = len(WAVEFORMS) * 24 * int(config["trials_per_image_channel_scs"])
    for model_snr in config["model_snr_db"]:
        for equalizer in EQUALIZERS:
            for scs_khz in config["scs_khz"]:
                output = _merged_root(
                    config, repository_root, model_snr, equalizer, scs_khz
                )
                output.mkdir(parents=True, exist_ok=True)
                temporary = output / "records.jsonl.tmp"
                total = 0
                seen = set()
                with temporary.open("w", encoding="utf-8") as destination:
                    for channel_index, channel in enumerate(CHANNELS):
                        source = _cell_root(
                            config,
                            repository_root,
                            model_snr,
                            equalizer,
                            scs_khz,
                            channel_index,
                        ) / "records.jsonl"
                        if _line_count(source) != expected_cell:
                            raise RuntimeError(f"incomplete cell journal: {source}")
                        count = 0
                        with source.open("r", encoding="utf-8") as handle:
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
                        "model_snr_db_active": int(model_snr),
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
                        "model_snr_db": int(model_snr),
                        "equalizer": equalizer,
                        "scs_khz": int(scs_khz),
                    }
                )


def run_awgn(config: dict, repository_root: str | Path, model_snr_db: int) -> Path:
    repository_root = Path(repository_root).resolve()
    model_snr_db = int(model_snr_db)
    output = (
        resolve_run_root(config, repository_root)
        / "measurements"
        / f"snr_{model_snr_db}"
        / "awgn"
    )
    count = int(config["awgn_trials_per_image"])
    expected = 24 * count
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "completed" and _line_count(output / "records.jsonl") == expected:
            return output
    images = _images(config, repository_root)
    lower, upper = map(float, _at_snr(config["curve_esnr_db"], model_snr_db))
    trials = []
    for image_index, image in enumerate(images):
        for local_trial in range(count):
            seeds = np.random.SeedSequence(
                [int(config["seed"]) + 70_000, model_snr_db, image_index, local_trial]
            ).generate_state(3)
            snr_db = float(np.random.default_rng(int(seeds[0])).uniform(lower - 1, upper + 1))
            trials.append(
                TrialContext(
                    trial_id=image_index * count + local_trial,
                    sample_id=image,
                    condition_id="AWGN/AWGN",
                    base_seed=int(config["seed"]) + 70_000,
                    channel_seed=int(seeds[1]),
                    noise_seed=int(seeds[2]),
                    transform_seed=int(config["seed"]) + 70_000,
                    metadata={
                        "model_snr_db": model_snr_db,
                        "channel": "AWGN",
                        "waveform": "AWGN",
                        "snr_db": snr_db,
                    },
                )
            )
    store = JsonlRunStore(output)
    store.write_config(
        {
            "baseline": "direct semantic-symbol complex AWGN",
            "model_snr_db": model_snr_db,
            "images": 24,
            "trials_per_image": count,
            "seed": int(config["seed"]) + 70_000,
        }
    )
    store.write_manifest({"status": "running", "started_unix": time.time()})
    run_study(
        [
            (
                trials,
                SemanticAWGNWaveform(),
                SimulationTransport(AWGNChannel(0.0)),
                Receiver(),
            )
        ],
        task=ImageReconstructionTask(image_root=repository_root),
        model=SemanticImageCodec(model_snr_db, checkpoint_root=repository_root / "logs"),
        store=store,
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
            "model_snr_db": model_snr_db,
        }
    )
    return output
