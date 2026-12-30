#!/usr/bin/env python3
"""Replot the retained seven-waveform USRP ESNR--PSNR dataset."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from semantic_otfs.files import sha256
from semantic_otfs.statistics import bootstrap_local_linear_contrasts
from semantic_otfs.studies.jsac_analysis import _save_single_curve_figure
from semantic_otfs.studies.jsac_new import WAVEFORMS


OUTPUT_RUN = (
    REPOSITORY_ROOT
    / "results/studies/jsac_new/20260327_USRP_10dB_100trials"
)
GRID = np.linspace(9.0, 11.0, 121)
LOCAL_LINEAR_AUDIT_BANDWIDTH_DB = 0.75
BOOTSTRAP_REPETITIONS = 2000
SEED = 20260327


def _bootstrap_global_cubic_curves(combined: pd.DataFrame) -> pd.DataFrame:
    """Fit the historical all-observation cubic with percentile bootstrap CI."""

    rows = []
    for waveform_index, waveform in enumerate(WAVEFORMS):
        part = combined[combined["config"] == waveform]
        x = part["esnr_db"].to_numpy(np.float64)
        y = part["psnr_db"].to_numpy(np.float64)
        coefficients = np.polyfit(x, y, deg=3)
        estimate = np.polyval(coefficients, GRID)
        rng = np.random.default_rng(SEED + waveform_index)
        bootstrap = np.empty((BOOTSTRAP_REPETITIONS, GRID.size), dtype=np.float64)
        for repetition in range(BOOTSTRAP_REPETITIONS):
            indices = rng.integers(0, x.size, size=x.size)
            coefficients = np.polyfit(x[indices], y[indices], deg=3)
            bootstrap[repetition] = np.polyval(coefficients, GRID)
        lower, upper = np.quantile(bootstrap, [0.025, 0.975], axis=0)
        for index, esnr_db in enumerate(GRID):
            rows.append(
                {
                    "waveform": waveform,
                    "esnr_db": float(esnr_db),
                    "estimate": float(estimate[index]),
                    "ci95_lower": float(lower[index]),
                    "ci95_upper": float(upper[index]),
                    "effective_samples": float(x.size),
                }
            )
    return pd.DataFrame(rows)


def _local_linear_audit_curves(combined: pd.DataFrame) -> pd.DataFrame:
    """Retain the alternative local estimate only for method auditing."""

    arrays = {}
    for waveform in WAVEFORMS:
        part = combined[combined["config"] == waveform].sort_values("trial_id")
        arrays[waveform] = (
            part["esnr_db"].to_numpy(np.float64),
            part["psnr_db"].to_numpy(np.float64),
        )
    result = bootstrap_local_linear_contrasts(
        arrays,
        np.array([10.0]),
        LOCAL_LINEAR_AUDIT_BANDWIDTH_DB,
        reference="raw",
        repetitions=100,
        seed=SEED,
        device="cpu",
        minimum_effective_samples=0.0,
        contrasts=(("DUP", "raw"),),
    )
    return pd.DataFrame(
        {
            "waveform": list(WAVEFORMS),
            "esnr_db": np.full(len(WAVEFORMS), 10.0),
            "estimate": [
                float(result["point_predictions"][waveform][0])
                for waveform in WAVEFORMS
            ],
        }
    )


def _fit_method_audit(combined: pd.DataFrame, curves: pd.DataFrame) -> pd.DataFrame:
    """Expose why the retained legacy cubic and local fit need not agree."""

    rows = []
    for waveform in WAVEFORMS:
        part = combined[combined["config"] == waveform]
        local = curves[
            (curves["waveform"] == waveform)
            & np.isclose(curves["esnr_db"], 10.0)
        ].iloc[0]
        in_view = part[part["esnr_db"].between(9.0, 11.0)]
        global_coefficients = np.polyfit(part["esnr_db"], part["psnr_db"], deg=3)
        view_coefficients = np.polyfit(
            in_view["esnr_db"], in_view["psnr_db"], deg=3
        )
        rows.append(
            {
                "waveform": waveform,
                "minimum_observed_esnr_db": float(part["esnr_db"].min()),
                "maximum_observed_esnr_db": float(part["esnr_db"].max()),
                "observations_9_to_11_db": int(len(in_view)),
                "local_linear_psnr_at_10db": float(local["estimate"]),
                "legacy_global_cubic_psnr_at_10db": float(
                    np.polyval(global_coefficients, 10.0)
                ),
                "restricted_9_to_11_cubic_psnr_at_10db": float(
                    np.polyval(view_coefficients, 10.0)
                ),
            }
        )
    return pd.DataFrame(rows)


def generate_usrp_curve(
    output_run: str | Path = OUTPUT_RUN,
    *,
    analysis_subdir: str | None = None,
) -> tuple[Path, Path]:
    """Recreate the retained USRP curve in any registered study directory."""

    output_run = Path(output_run).resolve()
    analysis_dir = output_run / "analysis"
    if analysis_subdir:
        analysis_dir = analysis_dir / analysis_subdir
    figure_dir = output_run / "figures"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    # Retain only the numerical columns used for the hardware figure.
    compact = REPOSITORY_ROOT / "paper_data/jsac"
    points = compact / "points_ota.csv"
    awgn_path = compact / "awgn_ota.csv"
    combined = pd.read_csv(points).rename(columns={
        "waveform": "config", "esnr": "esnr_db", "psnr": "psnr_db"
    })
    source = {"scatter_sha256": sha256(points), "awgn_sha256": sha256(awgn_path)}
    curves = _bootstrap_global_cubic_curves(combined)
    local_audit_curves = _local_linear_audit_curves(combined)
    curve_path = analysis_dir / "psnr_curves.csv"
    curves.to_csv(curve_path, index=False)
    audit_path = analysis_dir / "fit_method_audit_at_10dB.csv"
    _fit_method_audit(combined, local_audit_curves).to_csv(audit_path, index=False)

    frame = combined.rename(
        columns={"config": "waveform", "esnr_db": "esnr", "psnr_db": "psnr"}
    )
    awgn_source = pd.read_csv(awgn_path)
    awgn_coefficients = np.polyfit(
        awgn_source["esnr_db"], awgn_source["psnr_mean_db"], deg=3
    )
    awgn = pd.DataFrame(
        {
            "esnr_db": GRID,
            "estimate": np.polyval(awgn_coefficients, GRID),
            "effective_samples": np.full(GRID.size, len(awgn_source)),
        }
    )
    plot_config = {
        "model_snr_db": 10,
        "plot_esnr_db": [9.0, 11.0],
        "curve_minimum_effective_samples": 1.0,
        # The simulation figures contain thousands of points per curve. These
        # retained hardware data contain only 100, so use visible markers.
        "curve_scatter_alpha": 0.18,
        "curve_scatter_size": 7.0,
    }
    figure_path = _save_single_curve_figure(
        frame,
        curves,
        awgn,
        plot_config,
        "USRP",
        "psnr",
        "PSNR (dB)",
        figure_dir,
    )

    manifest = {
        "status": "completed",
        "source": source,
        "waveforms": list(WAVEFORMS),
        "equalizer": "ZF",
        "hardware": "retained USRP measurements; no hardware rerun",
        "fit": {
            "method": "global third-degree polynomial fit to all retained observations",
            "polynomial_degree": 3,
            "grid_db": [float(GRID[0]), float(GRID[-1]), int(GRID.size)],
            "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
            "interval": "pointwise 2.5--97.5 percentile bootstrap",
            "publication_esnr_range_db": [9.0, 11.0],
            "seed": SEED,
            "inference_scope": (
                "pointwise curve uncertainty only; the historical USRP captures "
                "do not establish paired waveform significance"
            ),
        },
        "outputs": {
            "curve_csv": str(curve_path.relative_to(REPOSITORY_ROOT)),
            "curve_csv_sha256": sha256(curve_path),
            "fit_method_audit_csv": str(audit_path.relative_to(REPOSITORY_ROOT)),
            "fit_method_audit_csv_sha256": sha256(audit_path),
            "figure_pdf": str(figure_path.relative_to(REPOSITORY_ROOT)),
            "figure_pdf_sha256": sha256(figure_path),
        },
    }
    manifest_path = (
        analysis_dir / "source_manifest.json"
        if analysis_subdir
        else output_run / "source_manifest.json"
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return figure_path, manifest_path


def main() -> None:
    figure_path, manifest_path = generate_usrp_curve()
    print(
        json.dumps(
            {"figure": str(figure_path), "manifest": str(manifest_path)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
