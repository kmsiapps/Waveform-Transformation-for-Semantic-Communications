#!/usr/bin/env python3
"""Report progress for the DeepMIMO CSI waveform study."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from semantic_otfs.studies.csi_waveform_multi import (
    _cell_root,
    _line_count,
    load_config,
    resolve_run_root,
)
from semantic_otfs.studies.jsac_new import CHANNELS, EQUALIZERS, WAVEFORMS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/csi_adjscc/deepmimo_i3_waveform_multi.yaml")
    args = parser.parse_args()
    config = load_config(REPOSITORY_ROOT / args.config)
    root = resolve_run_root(config, REPOSITORY_ROOT)
    expected_cell = len(WAVEFORMS) * int(config["sample_count"]) * int(config["trials_per_sample_channel_scs"])
    cells = []
    records = 0
    complete = 0
    for equalizer in EQUALIZERS:
        for scs in config["scs_khz"]:
            for channel_index, channel in enumerate(CHANNELS):
                count = _line_count(_cell_root(config, REPOSITORY_ROOT, equalizer, scs, channel_index) / "records.jsonl")
                records += min(count, expected_cell)
                if count == expected_cell:
                    complete += 1
                cells.append({"equalizer": equalizer, "scs_khz": scs, "channel": channel, "records": count})
    total = expected_cell * len(cells)
    status = "complete" if (root / "status/COMPLETE").is_file() else "failed" if (root / "status/FAILED").is_file() else "running"
    print(json.dumps({
        "status": status,
        "run_root": str(root),
        "completed_cells": complete,
        "total_cells": len(cells),
        "records": records,
        "expected_records": total,
        "percent": round(100.0 * records / max(total, 1), 2),
        "awgn_complete": (root / "measurements" / "snr_10" / "awgn" / "manifest.json").is_file(),
        "figures": sorted(str(path.relative_to(root)) for path in (root / "figures").glob("*.pdf")),
    }, indent=2))


if __name__ == "__main__":
    main()
