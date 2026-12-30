#!/usr/bin/env python3
"""Generate ADJSCC CSI arrays from a local DeepMIMO v4 scenario."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from semantic_otfs.data.csi_deepmimo import generate_deepmimo_splits


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(resolve(args.config).read_text())
    dataset = config["dataset"]
    manifests = generate_deepmimo_splits(
        resolve(dataset["source_root"]),
        resolve(dataset["root"]),
        {key: int(value) for key, value in dataset["splits"].items()},
        scenario=str(dataset.get("scenario", "i3_2p4")),
        transmitter_set_ids=dataset.get("transmitter_set_ids", [2, 3]),
        receiver_sizes=dataset.get("receiver_sizes"),
        num_tx_antennas=int(dataset.get("num_tx_antennas", 32)),
        num_subcarriers=int(dataset.get("num_subcarriers", 256)),
        bandwidth_hz=float(dataset.get("ofdm_bandwidth_hz", 20e6)),
        max_paths=int(dataset.get("max_paths", 25)),
        chunk_size=int(dataset.get("generation_chunk_size", 512)),
        seed=int(dataset.get("seed", 20260824)),
        overwrite=args.overwrite,
    )
    print(resolve(dataset["root"]) / "dataset_manifest.json")
    for split, manifest in manifests.items():
        print(f"{split}: {manifest['shape']}")


if __name__ == "__main__":
    main()
