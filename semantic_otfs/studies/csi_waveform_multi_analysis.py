"""Cubic-fit and paired-bootstrap analysis for CSI waveform curves."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from semantic_otfs.studies.csi_waveform_multi import (
    _at_snr,
    _merged_root,
    resolve_run_root,
)
from semantic_otfs.studies.jsac_analysis import _save_single_curve_figure
from semantic_otfs.studies.jsac_multi_image_analysis import (
    ALL_PAIRS,
    _analyze_awgn,
    _bootstrap_global_cubic_contrasts,
    _curve_contrast_rows,
    _curve_rows,
    _fixed_pairwise,
    _paired_arrays,
    _write_rows,
)
from semantic_otfs.studies.jsac_new import CHANNELS, EQUALIZERS, WAVEFORMS


def _wide(path: Path, scs_khz: int) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    long = pd.read_csv(path)
    frame = long.pivot(
        index=["trial_id", "condition_id", "sample_id"],
        columns="metric_name",
        values="value",
    ).reset_index()
    split = frame["condition_id"].str.split("/", n=1, expand=True)
    frame["channel"] = split[0]
    frame["waveform"] = split[1]
    frame["scs_khz"] = int(scs_khz)
    return frame.sort_values(
        ["scs_khz", "channel", "sample_id", "trial_id", "waveform"]
    ).reset_index(drop=True)


def load_frame(config: dict, repository_root: str | Path, equalizer: str) -> pd.DataFrame:
    repository_root = Path(repository_root).resolve()
    parts = [
        _wide(
            _merged_root(config, repository_root, str(equalizer).upper(), int(scs))
            / "metrics.csv",
            int(scs),
        )
        for scs in config["scs_khz"]
    ]
    frame = pd.concat(parts, ignore_index=True)
    expected = (
        len(config["scs_khz"])
        * len(CHANNELS)
        * len(WAVEFORMS)
        * int(config["sample_count"])
        * int(config["trials_per_sample_channel_scs"])
    )
    if len(frame) != expected:
        raise RuntimeError(f"incomplete CSI frame {equalizer}: {len(frame)}/{expected}")
    return frame


def _active_plot_config(config: dict) -> dict:
    model_snr = int(config["model_snr_db"])
    active = dict(config)
    active["model_snr_db"] = model_snr
    active["curve_esnr_db"] = list(map(float, _at_snr(config["curve_esnr_db"], model_snr)))
    active["target_esnr_db"] = list(map(float, _at_snr(config["target_esnr_db"], model_snr)))
    if "plot_esnr_db" in config:
        active["plot_esnr_db"] = _at_snr(config["plot_esnr_db"], model_snr)
    return active


def _target_summary(run_root: Path, fixed_rows: list[dict]) -> None:
    table = pd.DataFrame(fixed_rows)
    table.to_csv(run_root / "analysis/pairwise/all_contrasts.csv", index=False)
    dup = table[(table["scope"] == "overall") & (table["contrast"] == "DUP-raw")].copy()
    if len(dup) == 2:
        # NMSE is lower-is-better, so report OFDM minus DUP as the improvement.
        dup["ofdm_minus_dup_nmse_db"] = -dup["mean_difference"]
        dup["ci95_lower"] = -table.loc[dup.index, "ci95_upper"]
        dup["ci95_upper"] = -table.loc[dup.index, "ci95_lower"]
        dup.to_csv(run_root / "analysis/tables/dup_ofdm_nmse.csv", index=False)


def analyze(config: dict, repository_root: str | Path, device: str | None = None) -> Path:
    repository_root = Path(repository_root).resolve()
    run_root = resolve_run_root(config, repository_root)
    selected_device = str(device or config["device"])
    model_snr = int(config["model_snr_db"])
    active = _active_plot_config(config)
    grid = np.linspace(*active["curve_esnr_db"], 121)
    curves_root = run_root / "analysis/curves" / f"snr_{model_snr}"
    (run_root / "analysis/pairwise").mkdir(parents=True, exist_ok=True)
    (run_root / "analysis/tables").mkdir(parents=True, exist_ok=True)

    # Reuse the exact per-fixed-sample cubic bootstrap used by JSAC.
    awgn = _analyze_awgn(config, repository_root, model_snr, "nmse", selected_device)
    awgn_dir = curves_root / "awgn"
    awgn_dir.mkdir(parents=True, exist_ok=True)
    awgn.to_csv(awgn_dir / "nmse_curve.csv", index=False)

    curve_contrasts = []
    fixed_contrasts = []
    for equalizer_index, equalizer in enumerate(EQUALIZERS):
        frame = load_frame(config, repository_root, equalizer)
        arrays, clusters, sample_ids = _paired_arrays(frame, "nmse")
        result = _bootstrap_global_cubic_contrasts(
            arrays,
            grid,
            int(config["bootstrap_repetitions"]),
            int(config["seed"]) + model_snr * 100 + equalizer_index,
            selected_device,
            clusters,
            ALL_PAIRS,
            tuple(map(float, active["curve_esnr_db"])),
            sample_ids,
        )
        curve_rows = _curve_rows(result, model_snr, equalizer, "nmse")
        output = curves_root / equalizer
        _write_rows(output / "nmse_curves.csv", curve_rows)
        curve_contrasts.extend(_curve_contrast_rows(result, model_snr, equalizer, "nmse"))
        _save_single_curve_figure(
            frame,
            pd.DataFrame(curve_rows),
            awgn,
            active,
            equalizer,
            "nmse",
            "NMSE (dB)",
            run_root / "figures",
        )

        band = _at_snr(config["target_esnr_db"], model_snr)
        repetitions = int(config["bootstrap_repetitions"])
        base_seed = int(config["seed"]) + model_snr * 1_000 + equalizer_index * 500
        fixed_contrasts.extend(
            _fixed_pairwise(
                frame,
                "nmse",
                band,
                repetitions,
                base_seed,
                model_snr,
                equalizer,
                "overall",
                "all channels and SCS",
                selected_device,
            )
        )
        for scs_index, scs in enumerate(config["scs_khz"]):
            fixed_contrasts.extend(
                _fixed_pairwise(
                    frame[frame["scs_khz"] == int(scs)],
                    "nmse",
                    band,
                    repetitions,
                    base_seed + 10_000 + scs_index * 100,
                    model_snr,
                    equalizer,
                    "scs",
                    str(int(scs)),
                    selected_device,
                )
            )
        for channel_index, channel in enumerate(CHANNELS):
            fixed_contrasts.extend(
                _fixed_pairwise(
                    frame[frame["channel"] == channel],
                    "nmse",
                    band,
                    repetitions,
                    base_seed + 20_000 + channel_index * 100,
                    model_snr,
                    equalizer,
                    "channel",
                    channel,
                    selected_device,
                )
            )

    _write_rows(run_root / "analysis/curves/all_pairwise_curve_contrasts.csv", curve_contrasts)
    _target_summary(run_root, fixed_contrasts)
    report = {
        "status": "completed",
        "completed_unix": time.time(),
        "task": "DeepMIMO CSI compression",
        "model": str(config.get("model_description", "ADJSCC-CsiNet+ fixed at 10 dB")),
        "metric": "NMSE (dB; lower is better)",
        "model_snr_db": model_snr,
        "equalizers": list(EQUALIZERS),
        "scs_khz": list(map(int, config["scs_khz"])),
        "channels": list(CHANNELS),
        "waveforms": list(WAVEFORMS),
        "samples": int(config["sample_count"]),
        "sources_per_packet": int(config.get("sources_per_packet", 1)),
        "unique_target_sources": int(config["sample_count"]),
        "source_split": str(config["dataset_split"]),
        "bootstrap_unit": (
            "channel realization within fixed CSI-target packet/channel/SCS strata"
        ),
        "bootstrap_repetitions": int(config["bootstrap_repetitions"]),
        "curve_fit": (
            "third-degree polynomial restricted to the configured curve ESNR interval, "
            "fitted per fixed CSI target packet and equally averaged"
        ),
        "figures": [
            f"figures/{equalizer}_NMSE_curve_{model_snr}dB.pdf" for equalizer in EQUALIZERS
        ],
        "fixed_pairwise_contrasts": len(fixed_contrasts),
        "curve_pairwise_contrasts": len(curve_contrasts),
    }
    manifest = run_root / "analysis/analysis_manifest.json"
    manifest.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    study_path = run_root / "study_manifest.json"
    study = json.loads(study_path.read_text(encoding="utf-8"))
    study["status"] = "completed"
    study["analysis"] = report
    temporary = study_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(study, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(study_path)
    return manifest
