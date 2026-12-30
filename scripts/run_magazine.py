#!/usr/bin/env python3
"""Generate or replot all non-USRP Magazine figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_otfs.plotting.paper import (
    plot_magazine_papr_run,
    plot_magazine_symbol_distribution_run,
    plot_magazine_tf_noise_run,
    plot_magazine_time_distribution_run,
)
from semantic_otfs.studies.magazine import generate_all


OUTPUT = ROOT / "results" / "studies" / "magazine" / "regenerated"


def replot() -> dict[str, dict]:
    return {
        "symbol_distribution": plot_magazine_symbol_distribution_run(
            OUTPUT / "symbol-distribution"
        ),
        "papr": plot_magazine_papr_run(OUTPUT / "papr"),
        "waveform_distribution": plot_magazine_time_distribution_run(
            OUTPUT / "waveform-distribution"
        ),
        "tf_noise": plot_magazine_tf_noise_run(OUTPUT / "tf-noise"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "replot"))
    args = parser.parse_args()
    result = generate_all(OUTPUT) if args.command == "generate" else replot()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
