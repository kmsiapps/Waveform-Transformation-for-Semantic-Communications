#!/usr/bin/env python3
"""Evaluate one CSI checkpoint on direct AWGN and the TR 38.901 waveforms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from semantic_otfs.channels import AWGNChannel
from semantic_otfs.models import ADJSCCCsiCodec
from semantic_otfs.receiver import Receiver
from semantic_otfs.runner import run_study
from semantic_otfs.store import JsonlRunStore
from semantic_otfs.studies.jsac_new import CHANNELS, build_channel
from semantic_otfs.tasks import CSICompressionTask
from semantic_otfs.transports import SimulationTransport
from semantic_otfs.types import TrialContext
from semantic_otfs.waveforms import FramedMIMOWaveform, SemanticAWGNWaveform


def resolve(path):
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def prepare_samples(dataset_root: Path, output_root: Path, count: int) -> list[str]:
    array = np.load(dataset_root / "test.npy", mmap_mode="r")
    count = min(int(count), int(array.shape[0]))
    directory = output_root / "samples"
    directory.mkdir(parents=True, exist_ok=True)
    output = []
    for index in range(count):
        path = directory / f"test_{index:05d}.npy"
        if not path.exists():
            np.save(path, np.asarray(array[index], dtype=np.complex64))
        output.append(str(path))
    return output


def trials(samples, condition_id, snr_db, count, seed, channel_index):
    output = []
    for sample_index, sample in enumerate(samples):
        for local_trial in range(int(count)):
            trial_id = sample_index * int(count) + local_trial
            values = np.random.SeedSequence(
                [int(seed), int(channel_index) + 1, sample_index, local_trial]
            ).generate_state(3)
            output.append(
                TrialContext(
                    trial_id=trial_id,
                    sample_id=sample,
                    condition_id=condition_id,
                    base_seed=int(seed),
                    channel_seed=int(values[0]),
                    noise_seed=int(values[1]),
                    transform_seed=int(values[2]),
                    metadata={"snr_db": float(snr_db)},
                )
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    config = yaml.safe_load(resolve(args.config).read_text())
    benchmark = config["benchmark"]
    checkpoint = resolve(args.checkpoint or benchmark["checkpoint"])
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    output_root = resolve(benchmark["output_root"])
    samples = prepare_samples(
        resolve(config["dataset"]["root"]), output_root, benchmark["sample_count"]
    )
    task = CSICompressionTask()
    equalizer = str(benchmark.get("equalizer", "ZF")).upper()
    legacy_phy = benchmark.get("legacy_phy")
    for snr_db in benchmark["snr_db"]:
        run_root = output_root / f"snr_{float(snr_db):g}db" / equalizer
        store = JsonlRunStore(run_root)
        store.write_config(config)
        conditions = [
            (
                trials(
                    samples,
                    "AWGN/AWGN",
                    snr_db,
                    benchmark["trials_per_sample"],
                    benchmark["seed"],
                    -1,
                ),
                SemanticAWGNWaveform(),
                SimulationTransport(AWGNChannel(float(snr_db))),
                Receiver(),
            )
        ]
        for channel_index, channel_name in enumerate(benchmark.get("channels", CHANNELS)):
            channel = build_channel(
                channel_name,
                benchmark.get("device", "cuda"),
                benchmark.get("generation_device", "cpu"),
                int(benchmark.get("generation_batch_size", 128)),
                legacy_phy,
                float(benchmark.get("tdl_delay_spread_ns", 300.0)),
            )
            for waveform_name in benchmark["waveforms"]:
                waveform = FramedMIMOWaveform(
                    waveform_name,
                    model_snr_db=int(round(float(snr_db))),
                    scs_khz=int(benchmark.get("scs_khz", 15)),
                )
                condition_id = f"{channel_name}/{waveform_name}"
                receiver_config = {}
                if legacy_phy is not None:
                    receiver_config["resource_grid_noise"] = {
                        "kind": "legacy_fsn",
                        "alpha": float(legacy_phy["fsn_alpha"]),
                        "f0": float(legacy_phy["fsn_f0"]),
                    }
                conditions.append(
                    (
                        trials(
                            samples,
                            condition_id,
                            snr_db,
                            benchmark["trials_per_sample"],
                            benchmark["seed"],
                            channel_index,
                        ),
                        waveform,
                        SimulationTransport(channel),
                        Receiver(
                            config=receiver_config,
                            layout=waveform.layout,
                            equalizer=equalizer,
                            device=benchmark.get("device", "cuda"),
                        ),
                    )
                )
        run_study(
            conditions,
            task=task,
            model=ADJSCCCsiCodec(checkpoint, snr_db=float(snr_db)),
            store=store,
            metric_names=("nmse", "esnr"),
            device=benchmark.get("device", "cuda"),
            batch_size=int(benchmark.get("batch_size", 8)),
        )
        store.write_manifest(
            {
                "status": "completed",
                "checkpoint": str(checkpoint),
                "snr_db": float(snr_db),
                "conditions": [value[0][0].condition_id for value in conditions],
            }
        )
        print(json.dumps({"completed": str(run_root)}), flush=True)


if __name__ == "__main__":
    main()
