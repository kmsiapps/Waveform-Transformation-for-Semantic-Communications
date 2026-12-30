"""Build the compact paper experiment from one validated YAML document."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from semantic_otfs.channels import AWGNChannel, ScenarioChannel, TDLCDLChannel
from semantic_otfs.models import SemanticImageCodec
from semantic_otfs.plotting import plot_esnr_psnr
from semantic_otfs.receiver import Receiver
from semantic_otfs.runner import run_study
from semantic_otfs.store import RunStore
from semantic_otfs.tasks import ImageReconstructionTask
from semantic_otfs.transports import SimulationTransport
from semantic_otfs.types import TrialContext
from semantic_otfs.waveforms import FramedMIMOWaveform, SemanticAWGNWaveform


PAPER_WAVEFORMS = ("raw", "D", "P", "U", "UP", "DUP")
ALLOWED_KEYS = {
    "output",
    "image",
    "model_snr_db",
    "waveforms",
    "channels",
    "scs_khz",
    "snr_db",
    "trials",
    "batch_size",
    "seed",
    "device",
    "awgn_baseline",
    "equalizer",
}


def load_experiment_config(path: str | Path) -> dict:
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("experiment YAML must contain one mapping")
    unknown = set(config) - ALLOWED_KEYS
    if unknown:
        raise ValueError(f"unknown experiment settings: {sorted(unknown)}")
    required = {"output", "image", "model_snr_db", "channels", "trials"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"missing experiment settings: {sorted(missing)}")
    output = {
        "output": str(config["output"]),
        "image": str(config["image"]),
        "model_snr_db": int(config["model_snr_db"]),
        "waveforms": list(config.get("waveforms", PAPER_WAVEFORMS)),
        "channels": list(config["channels"]),
        "scs_khz": int(config.get("scs_khz", 15)),
        "snr_db": [float(value) for value in config.get("snr_db", [16.5, 27.5])],
        "trials": int(config["trials"]),
        "batch_size": int(config.get("batch_size", 8)),
        "seed": int(config.get("seed", 20260818)),
        "device": str(config.get("device", "cuda")),
        "awgn_baseline": bool(config.get("awgn_baseline", True)),
        "equalizer": str(config.get("equalizer", "ZF")).upper(),
    }
    if output["trials"] <= 0 or output["batch_size"] <= 0:
        raise ValueError("trials and batch_size must be positive")
    if len(output["snr_db"]) != 2 or output["snr_db"][0] >= output["snr_db"][1]:
        raise ValueError("snr_db must be [minimum, maximum]")
    if set(output["waveforms"]) - set(PAPER_WAVEFORMS):
        raise ValueError(f"waveforms must be selected from {PAPER_WAVEFORMS}")
    if output["equalizer"] not in {"ZF", "MMSE"}:
        raise ValueError("equalizer must be ZF or MMSE")
    return output


def _channel(name: str, device: str):
    normalized = str(name).upper()
    common = {
        "carrier_frequency_hz": 2.2e9,
        "num_rx_ant": 2,
        "num_tx_ant": 2,
        "device": device,
    }
    if normalized in {"UMI", "UMA", "RMA"}:
        return ScenarioChannel(scenario=name, **common)
    if normalized.startswith("TDL-") or normalized.startswith("CDL-"):
        family, profile = normalized.split("-", 1)
        return TDLCDLChannel(
            family=family,
            profile=profile,
            delay_spread_s=100e-9,
            **common,
        )
    raise ValueError("channels must be UMi, UMa, RMa, or a TDL/CDL profile such as TDL-A")


def _trials(config: dict, condition_id: str, snr_interval) -> list[TrialContext]:
    output = []
    for trial_id in range(config["trials"]):
        seeds = np.random.SeedSequence([config["seed"], trial_id]).generate_state(3)
        snr_rng = np.random.default_rng(int(seeds[0]))
        output.append(
            TrialContext(
                trial_id=trial_id,
                sample_id=config["image"],
                condition_id=condition_id,
                base_seed=config["seed"],
                channel_seed=int(seeds[1]),
                noise_seed=int(seeds[2]),
                transform_seed=config["seed"],
                metadata={"snr_db": float(snr_rng.uniform(*snr_interval))},
            )
        )
    return output


def run_config(config: dict, root: str | Path = ".") -> Path:
    root = Path(root).resolve()
    run_dir = root / config["output"]
    store = RunStore(run_dir)
    store.write_config(config)
    task = ImageReconstructionTask(image_root=root)
    model = SemanticImageCodec(config["model_snr_db"], checkpoint_root=root / "logs")
    conditions = []

    if config["awgn_baseline"]:
        name = "AWGN/AWGN"
        interval = (
            config["model_snr_db"] - 2.5,
            config["model_snr_db"] + 2.5,
        )
        conditions.append(
            (
                _trials(config, name, interval),
                SemanticAWGNWaveform(),
                SimulationTransport(AWGNChannel(0.0)),
                Receiver(),
            )
        )

    for channel_name in config["channels"]:
        channel = _channel(channel_name, config["device"])
        for waveform_name in config["waveforms"]:
            waveform = FramedMIMOWaveform(
                waveform_name,
                model_snr_db=config["model_snr_db"],
                scs_khz=config["scs_khz"],
            )
            condition_id = f"{channel_name}/{waveform_name}"
            conditions.append(
                (
                    _trials(config, condition_id, config["snr_db"]),
                    waveform,
                    SimulationTransport(channel),
                    Receiver(
                        layout=waveform.layout,
                        equalizer=config["equalizer"],
                        device=config["device"],
                    ),
                )
            )

    run_study(
        conditions,
        task=task,
        model=model,
        store=store,
        device=config["device"],
        batch_size=config["batch_size"],
    )
    store.write_manifest(
        {
            "status": "completed",
            "equalizer": config["equalizer"],
            "mimo": "2x2",
            "carrier_frequency_hz": 2.2e9,
            "conditions": (
                (["AWGN/AWGN"] if config["awgn_baseline"] else [])
                + [
                    f"{channel}/{waveform}"
                    for channel in config["channels"]
                    for waveform in config["waveforms"]
                ]
            ),
        }
    )
    plot_esnr_psnr(run_dir, config["channels"], config["model_snr_db"])
    return run_dir
