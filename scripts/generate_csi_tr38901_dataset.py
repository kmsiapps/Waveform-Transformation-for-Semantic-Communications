#!/usr/bin/env python3
"""Generate isolated TR 38.901 CSI data for ADJSCC-CsiNet+ training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from semantic_otfs.data.csi_tr38901 import generate_csi_split


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default=None, help="Sionna device (cpu or cuda:0)")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    dataset = config["dataset"]
    output_dir = Path(dataset["root"])
    if not output_dir.is_absolute():
        output_dir = REPOSITORY_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for split, count in dataset["splits"].items():
        manifests[split] = generate_csi_split(
            output_dir,
            split,
            int(count),
            int(dataset["seed"]) + {"train": 0, "val": 1, "test": 2}[split],
            batch_size=int(dataset.get("generation_batch_size", 128)),
            environments=dataset["environments"],
            num_subcarriers=int(dataset.get("num_subcarriers", 256)),
            num_tx_antennas=int(dataset.get("num_tx_antennas", 32)),
            subcarrier_spacing_hz=float(dataset.get("subcarrier_spacing_hz", 15e3)),
            carrier_frequency_hz=float(dataset.get("carrier_frequency_hz", 2.2e9)),
            delay_spread_s=float(dataset.get("delay_spread_s", 300e-9)),
            device=args.device or dataset.get("generation_device", "cpu"),
            overwrite=args.overwrite,
        )
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifests, indent=2) + "\n"
    )
    print(output_dir / "dataset_manifest.json")


if __name__ == "__main__":
    main()
