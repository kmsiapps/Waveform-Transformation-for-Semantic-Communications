#!/usr/bin/env python3
"""Run or resume one YAML experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_otfs.experiment import load_experiment_config, run_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = load_experiment_config(args.config)
    print(run_config(config, ROOT))


if __name__ == "__main__":
    main()
