#!/usr/bin/env python3
"""Report progress for the comprehensive multi-image JSAC study."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from semantic_otfs.studies.jsac_multi_image import (
    _cell_root,
    load_config,
    resolve_run_root,
)
from semantic_otfs.studies.jsac_new import CHANNELS, EQUALIZERS, WAVEFORMS


def _lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def _running(path: Path) -> bool:
    try:
        os.kill(int(path.read_text().strip()), 0)
        return True
    except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paper/jsac_minor.yaml")
    args = parser.parse_args()
    config = load_config(REPOSITORY_ROOT / args.config)
    run_root = resolve_run_root(config, REPOSITORY_ROOT)
    expected_cell = len(WAVEFORMS) * 24 * int(config["trials_per_image_channel_scs"])
    expected_cells = (
        len(config["model_snr_db"])
        * len(EQUALIZERS)
        * len(config["scs_khz"])
        * len(CHANNELS)
    )
    total_expected = expected_cells * expected_cell
    total_records = 0
    completed_cells = 0
    print(f"run_root: {run_root}")
    for model_snr in config["model_snr_db"]:
        for equalizer in EQUALIZERS:
            for scs in config["scs_khz"]:
                records = 0
                complete = 0
                for channel_index in range(len(CHANNELS)):
                    cell = _cell_root(
                        config,
                        REPOSITORY_ROOT,
                        int(model_snr),
                        equalizer,
                        int(scs),
                        channel_index,
                    )
                    count = _lines(cell / "records.jsonl")
                    records += min(count, expected_cell)
                    manifest = cell / "manifest.json"
                    if manifest.is_file():
                        try:
                            status = json.loads(manifest.read_text()).get("status")
                        except json.JSONDecodeError:
                            status = None
                        if status == "completed" and count == expected_cell:
                            complete += 1
                total_records += records
                completed_cells += complete
                print(
                    f"{int(model_snr):2d} dB {equalizer:4s} {int(scs):2d} kHz: "
                    f"{records:6d}/{8 * expected_cell:6d} records, {complete}/8 channels"
                )
    if (run_root / "status" / "COMPLETE").exists():
        state = "COMPLETE"
    elif (run_root / "status" / "FAILED").exists():
        state = "FAILED"
    elif _running(run_root / "status" / "controller.pid"):
        state = "IN PROGRESS"
    else:
        state = "NOT STARTED" if total_records == 0 else "STOPPED"
    print(
        f"overall: {total_records}/{total_expected} "
        f"({100 * total_records / total_expected:.2f}%), "
        f"cells {completed_cells}/{expected_cells}"
    )
    print(f"state: {state}")


if __name__ == "__main__":
    main()

