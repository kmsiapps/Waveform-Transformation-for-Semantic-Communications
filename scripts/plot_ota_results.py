#!/usr/bin/env python3
"""Generate the OTA quicklook plot and local ESNR fits from an existing JSONL."""

from __future__ import annotations

import argparse
from pathlib import Path

from usrp_rx_host import generate_ota_quicklook


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--target-esnr-db", type=float, default=10.0)
    parser.add_argument("--fit-window-db", type=float, default=1.0)
    parser.add_argument(
        "--awgn-baseline",
        type=Path,
        default=Path("configs/ota/awgn_baseline.csv"),
    )
    args = parser.parse_args(argv)
    artifacts = generate_ota_quicklook(
        args.jsonl,
        args.output_dir,
        target_esnr_db=args.target_esnr_db,
        fit_window_db=args.fit_window_db,
        awgn_baseline_path=args.awgn_baseline,
    )
    for name, path in artifacts.items():
        if path is not None:
            print(f"{name}={path}")


if __name__ == "__main__":
    main()
