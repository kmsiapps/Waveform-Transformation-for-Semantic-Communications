#!/usr/bin/env python3
"""Run or analyze the comprehensive paired multi-image JSAC study."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from semantic_otfs.studies.jsac_multi_image import (
    initialize_run,
    load_config,
    merge,
    resolve_run_root,
    run_awgn,
    run_worker,
    validate_environment,
)


DEFAULT_CONFIG = "configs/paper/jsac_minor.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "validate",
            "root",
            "init",
            "worker",
            "merge",
            "awgn",
            "diagnostics",
            "covariance",
            "analyze",
        ),
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--model-snr", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()
    config = load_config(REPOSITORY_ROOT / args.config)

    if config.get("mmse_diagonal_gain_correction", False):
        from scripts.jsac_minor_receiver import install
        install()
    if args.command == "validate":
        print(json.dumps(validate_environment(config, REPOSITORY_ROOT), indent=2))
    elif args.command == "root":
        print(resolve_run_root(config, REPOSITORY_ROOT))
    elif args.command == "init":
        print(initialize_run(config, REPOSITORY_ROOT))
    elif args.command == "worker":
        if args.worker_index is None:
            parser.error("worker requires --worker-index")
        run_worker(config, REPOSITORY_ROOT, args.worker_index)
    elif args.command == "merge":
        merge(config, REPOSITORY_ROOT)
    elif args.command == "awgn":
        if args.model_snr is None:
            parser.error("awgn requires --model-snr")
        run_awgn(config, REPOSITORY_ROOT, args.model_snr)
    elif args.command == "analyze":
        from semantic_otfs.studies.jsac_multi_image_analysis import analyze

        print(analyze(config, REPOSITORY_ROOT, device=args.device))
    elif args.command == "diagnostics":
        from semantic_otfs.studies.jsac_multi_image_diagnostics import (
            generate_10db_diagnostics,
        )

        print(
            "\n".join(
                map(str, generate_10db_diagnostics(config, REPOSITORY_ROOT))
            )
        )
    elif args.command == "covariance":
        from semantic_otfs.studies.jsac_multi_image_diagnostics import (
            generate_covariance_diagnostics,
        )

        print(
            "\n".join(
                map(str, generate_covariance_diagnostics(config, REPOSITORY_ROOT))
            )
        )


if __name__ == "__main__":
    main()
