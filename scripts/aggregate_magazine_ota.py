#!/usr/bin/env python3
"""Aggregate multi-location Magazine OTA captures into paper-style curves."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPOSITORY_ROOT / "results/studies/magazine_new/ota"
EXPECTED_BUNDLE_ID = "fa9d87531e7fc4561ecf"
WAVEFORMS = ("raw", "U", "DUP", "DFT-S-OFDM", "Tx-WOLA OFDM")
DISPLAY_LABELS = {
    "raw": "OFDM",
    "U": "OTFS",
    "DUP": "Spreading",
    "DFT-S-OFDM": "DFT-S-OFDM",
    "Tx-WOLA OFDM": "WOLA",
}
COLORS = {
    "raw": "#202020",
    "U": "#1f77b4",
    "DUP": "#9467bd",
    "DFT-S-OFDM": "#ff7f0e",
    "Tx-WOLA OFDM": "#2ca02c",
}
METRICS = {
    "psnr": ("image_reconstruction", "psnr_db", "PSNR (dB)"),
    "ssim": ("image_reconstruction", "ssim", "SSIM"),
    "nmse": ("csi_compression", "nmse_db", "NMSE (dB)"),
}
# These two capture directories are consecutive 50-sample runs from the same
# physical indoor-LOS setup.  Treat them as one 100-sample setup so that this
# environment receives the same weight as the other OTA setups.
SETUP_ALIASES = {
    "indoor_los_20260903_172229": "indoor_los_20260903",
    "indoor_los_20260903_173953": "indoor_los_20260903",
}
# Fixed three-panel page size shared with the waveform-distribution figure.
PAPER_CURVE_SIZE_IN = (209.3896875 / 72.0, 208.023 / 72.0)
HALF_CURVE_SIZE_IN = (3.50, 2.50)
SCATTER_ALPHA = 0.035
SCATTER_SIZE = 4.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_jsonl(path: Path, setup: str) -> tuple[list[dict], int]:
    records = []
    malformed = 0
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            value["ota_setup"] = setup
            value["source_line"] = line_number
            records.append(value)
    return records, malformed


def _discover(root: Path) -> list[Path]:
    setups = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or directory.name == "aggregated":
            continue
        required = (directory / "measurements.jsonl", directory / "run_config.json")
        photos = tuple(directory.glob("*.jpg"))
        photo_is_valid = len(photos) == 1 or (
            directory.name in SETUP_ALIASES and len(photos) == 0
        )
        if all(path.is_file() for path in required) and photo_is_valid:
            setups.append(directory)
    if not setups:
        raise FileNotFoundError(f"no complete OTA setup directories found under {root}")
    return setups


def _target_quotas(arguments: dict) -> tuple[tuple[float, ...], tuple[int, ...]]:
    targets = tuple(map(float, arguments.get("target_esnr_grid") or ()))
    total = int(arguments.get("in_band_per_waveform_count", 0))
    if not targets or total <= 0:
        raise RuntimeError("OTA run has no balanced target-ESNR quota")
    base, remainder = divmod(total, len(targets))
    quotas = np.full(len(targets), base, dtype=np.int64)
    if remainder:
        rng = np.random.default_rng(int(arguments.get("seed", 1234)))
        quotas[rng.permutation(len(targets))[:remainder]] += 1
    return targets, tuple(map(int, quotas))


def _collect(root: Path, lower: float, upper: float):
    records = []
    inventory = []
    bundle_ids = set()
    awgn_hashes = set()
    equalizers = set()
    for directory in _discover(root):
        setup = SETUP_ALIASES.get(directory.name, directory.name)
        config_path = directory / "run_config.json"
        measurement_path = directory / "measurements.jsonl"
        awgn_path = directory / "awgn_baseline.csv"
        photos = tuple(directory.glob("*.jpg"))
        photo = photos[0] if photos else None
        if not awgn_path.is_file():
            raise FileNotFoundError(awgn_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        arguments = config.get("arguments", {})
        targets, quotas = _target_quotas(arguments)
        bundle_id = str(config.get("bundle_id", ""))
        bundle_ids.add(bundle_id)
        awgn_hashes.add(_sha256(awgn_path))
        values, malformed = _load_jsonl(measurement_path, setup)
        accepted_counts = {}
        for value in values:
            value["quota_accepted"] = False
            if not value.get("valid", True) or not value.get(
                "in_target_esnr_band", False
            ):
                continue
            target_index = int(value.get("target_esnr_grid_index", -1))
            if not 0 <= target_index < len(targets):
                raise RuntimeError(
                    f"{directory.name}: invalid target grid index {target_index}"
                )
            if not np.isclose(float(value["target_esnr_db"]), targets[target_index]):
                raise RuntimeError(f"{directory.name}: target grid metadata mismatch")
            key = (
                str(value.get("task_kind")),
                str(value.get("waveform")),
                target_index,
            )
            count = accepted_counts.get(key, 0)
            if count < quotas[target_index]:
                value["quota_accepted"] = True
                accepted_counts[key] = count + 1
        expected_keys = {
            (str(task), str(waveform), target_index)
            for task in config.get("task_kinds", ())
            for waveform in config.get("waveform_names", ())
            for target_index in range(len(targets))
        }
        if set(accepted_counts) != expected_keys or any(
            accepted_counts[key] != quotas[key[2]] for key in expected_keys
        ):
            raise RuntimeError(f"{directory.name}: target quota was not completed")
        records.extend(values)
        valid = [value for value in values if value.get("valid", True)]
        equalizers.update(
            str(value.get("equalizer")) for value in valid if value.get("equalizer")
        )
        fit_values = [
            value
            for value in valid
            if value["quota_accepted"]
        ]
        inventory.append(
            {
                "setup": setup,
                "source_run": directory.name,
                "photo": str(photo.relative_to(root)) if photo else "",
                "photo_sha256": _sha256(photo) if photo else "",
                "measurements": str(measurement_path.relative_to(root)),
                "measurements_sha256": _sha256(measurement_path),
                "run_config": str(config_path.relative_to(root)),
                "run_config_sha256": _sha256(config_path),
                "bundle_id": bundle_id,
                "records": len(values),
                "valid_records": len(valid),
                "invalid_records": len(values) - len(valid),
                "malformed_lines": malformed,
                "quota_accepted_records": len(fit_values),
                "quota_per_task_waveform": int(sum(quotas)),
                "target_esnr_grid_db": ";".join(map(str, targets)),
                "quota_per_target": ";".join(map(str, quotas)),
            }
        )
    if bundle_ids != {EXPECTED_BUNDLE_ID}:
        raise RuntimeError(f"OTA setup bundle IDs differ: {sorted(bundle_ids)}")
    if len(awgn_hashes) != 1:
        raise RuntimeError("OTA setups do not contain the same AWGN baseline")
    if equalizers != {"ZF"}:
        raise RuntimeError(f"expected only ZF OTA measurements, found {equalizers}")
    return records, pd.DataFrame(inventory), next(iter(awgn_hashes))


def _selected_frame(records: list[dict]) -> pd.DataFrame:
    rows = []
    for value in records:
        esnr = value.get("esnr_db", np.nan)
        if (
            not value.get("valid", True)
            or not value.get("quota_accepted", False)
            or not np.isfinite(esnr)
        ):
            continue
        esnr = float(esnr)
        metric = None
        for name, (task, field, _) in METRICS.items():
            if value.get("task_kind") == task and np.isfinite(
                value.get(field, np.nan)
            ):
                metric = name
                break
        if metric is None:
            continue
        rows.append(
            {
                "ota_setup": value["ota_setup"],
                "source_line": int(value["source_line"]),
                "measurement_id": int(value["measurement_id"]),
                "timestamp_unix": float(value.get("timestamp_unix", np.nan)),
                "task_kind": value["task_kind"],
                "waveform": value["waveform"],
                "equalizer": value.get("equalizer"),
                "esnr_db": esnr,
                "target_esnr_db": float(value.get("target_esnr_db", np.nan)),
                "in_target_esnr_band": bool(
                    value.get("in_target_esnr_band", False)
                ),
                "quota_accepted": True,
                "rx_gain_db": float(value.get("rx_gain_db", np.nan)),
                "psnr_db": float(value.get("psnr_db", np.nan)),
                "ssim": float(value.get("ssim", np.nan)),
                "nmse_db": float(value.get("nmse_db", np.nan)),
            }
        )
    frame = pd.DataFrame(rows)
    expected = set(WAVEFORMS)
    for metric, (task, _, _) in METRICS.items():
        present = set(frame.loc[frame["task_kind"] == task, "waveform"])
        if present != expected:
            raise RuntimeError(f"{metric} waveform set differs: {sorted(present)}")
    return frame.sort_values(
        ["task_kind", "waveform", "ota_setup", "measurement_id"]
    ).reset_index(drop=True)


def _design(x: np.ndarray, center: float, scale: float) -> np.ndarray:
    z = (np.asarray(x, np.float64) - center) / scale
    return np.stack((np.ones_like(z), z, z**2, z**3), axis=-1)


def _fit_coefficients(x: np.ndarray, y: np.ndarray, center: float, scale: float):
    design = _design(x, center, scale)
    gram = design.T @ design
    ridge = max(float(np.trace(gram) / 4.0), 1.0) * 1e-12
    return np.linalg.solve(gram + ridge * np.eye(4), design.T @ y)


def _bootstrap_setup_curve(
    part: pd.DataFrame,
    response: str,
    grid: np.ndarray,
    repetitions: int,
    seed: int,
    center: float,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    x = part["esnr_db"].to_numpy(np.float64)
    y = part[response].to_numpy(np.float64)
    if len(x) < 8 or np.unique(x).size < 4:
        raise RuntimeError("each setup/waveform curve requires at least 8 observations")
    grid_design = _design(grid, center, scale)
    point = grid_design @ _fit_coefficients(x, y, center, scale)
    design = _design(x, center, scale)
    rng = np.random.default_rng(seed)
    counts = np.zeros((repetitions, len(x)), np.float64)
    # Preserve the three-point AGC acquisition design in every bootstrap draw.
    target_values = part["target_esnr_db"].to_numpy(np.float64)
    strata = np.where(np.isfinite(target_values), target_values, -1.0)
    for target in np.unique(strata):
        rows = np.flatnonzero(strata == target)
        sampled = rng.integers(0, len(rows), size=(repetitions, len(rows)))
        local = np.zeros((repetitions, len(rows)), np.float64)
        np.add.at(local, (np.arange(repetitions)[:, None], sampled), 1.0)
        counts[:, rows] = local
    gram_rows = np.einsum("ni,nj->nij", design, design)
    gram = np.einsum("bn,nij->bij", counts, gram_rows)
    rhs = np.einsum("bn,ni,n->bi", counts, design, y)
    ridge = np.maximum(np.trace(gram, axis1=1, axis2=2) / 4.0, 1.0) * 1e-12
    coefficients = np.linalg.solve(
        gram + ridge[:, None, None] * np.eye(4)[None], rhs[..., None]
    )[..., 0]
    return point, coefficients @ grid_design.T


def _curves(
    frame: pd.DataFrame,
    metric: str,
    grid: np.ndarray,
    repetitions: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    task, response, _ = METRICS[metric]
    metric_frame = frame[frame["task_kind"] == task]
    setups = tuple(sorted(metric_frame["ota_setup"].unique()))
    center = float(np.mean(grid))
    scale = max(float(np.ptp(grid)) / 2.0, 1.0)
    rows = []
    target_rows = []
    setup_target_rows = []
    for waveform_index, waveform in enumerate(WAVEFORMS):
        points = []
        bootstrap = []
        setup_counts = []
        for setup_index, setup in enumerate(setups):
            part = metric_frame[
                (metric_frame["waveform"] == waveform)
                & (metric_frame["ota_setup"] == setup)
            ]
            point, samples = _bootstrap_setup_curve(
                part,
                response,
                grid,
                repetitions,
                seed + waveform_index * 10_000 + setup_index,
                center,
                scale,
            )
            points.append(point)
            bootstrap.append(samples)
            setup_counts.append(len(part))
            center_index = int(np.argmin(np.abs(grid - 10.0)))
            setup_target_rows.append(
                {
                    "metric": metric,
                    "waveform": waveform,
                    "ota_setup": setup,
                    "esnr_db": float(grid[center_index]),
                    "estimate": float(point[center_index]),
                    "observations": int(len(part)),
                }
            )
        estimate = np.mean(points, axis=0)
        bootstrap = np.asarray(bootstrap, np.float64)
        setup_rng = np.random.default_rng(seed + waveform_index * 10_000 + 9_999)
        setup_draws = setup_rng.integers(
            0, len(setups), size=(repetitions, len(setups))
        )
        bootstrap_mean = np.mean(
            bootstrap[
                setup_draws,
                np.arange(repetitions, dtype=np.int64)[:, None],
                :,
            ],
            axis=1,
        )
        lower, upper = np.quantile(bootstrap_mean, [0.025, 0.975], axis=0)
        for index, esnr in enumerate(grid):
            rows.append(
                {
                    "metric": metric,
                    "waveform": waveform,
                    "esnr_db": float(esnr),
                    "estimate": float(estimate[index]),
                    "ci95_lower": float(lower[index]),
                    "ci95_upper": float(upper[index]),
                    "setup_count": len(setups),
                    "observations": int(sum(setup_counts)),
                    "minimum_setup_observations": int(min(setup_counts)),
                    "maximum_setup_observations": int(max(setup_counts)),
                }
            )
        center_index = int(np.argmin(np.abs(grid - 10.0)))
        target_rows.append(
            {
                "metric": metric,
                "waveform": waveform,
                "esnr_db": float(grid[center_index]),
                "estimate": float(estimate[center_index]),
                "ci95_lower": float(lower[center_index]),
                "ci95_upper": float(upper[center_index]),
                "setup_count": len(setups),
                "observations": int(sum(setup_counts)),
            }
        )
    return (
        pd.DataFrame(rows),
        pd.DataFrame(target_rows),
        pd.DataFrame(setup_target_rows),
    )


def _awgn_curve(path: Path, metric: str, grid: np.ndarray) -> np.ndarray:
    task, _, _ = METRICS[metric]
    column = {
        "psnr": "psnr_mean_db",
        "ssim": "ssim_mean",
        "nmse": "nmse_mean_db",
    }[metric]
    frame = pd.read_csv(path)
    part = frame[(frame["task_kind"] == task) & frame[column].notna()]
    x = part["esnr_db"].to_numpy(np.float64)
    y = part[column].to_numpy(np.float64)
    keep = (x >= float(grid[0])) & (x <= float(grid[-1]))
    return np.polyval(np.polyfit(x[keep], y[keep], 3), grid)


def _save_figure(
    frame: pd.DataFrame,
    curves: pd.DataFrame,
    awgn: np.ndarray,
    metric: str,
    grid: np.ndarray,
    output: Path,
    *,
    layout: str = "third",
) -> None:
    import matplotlib.pyplot as plt

    if layout not in {"third", "half"}:
        raise ValueError(f"unsupported curve layout: {layout}")
    half_width = layout == "half"
    figure_size = HALF_CURVE_SIZE_IN if half_width else PAPER_CURVE_SIZE_IN
    axis_fontsize = 10 if half_width else 11
    tick_fontsize = 8 if half_width else 8.5
    inset_tick_fontsize = 6 if half_width else 6.5
    legend_fontsize = 7 if half_width else 7.5
    if half_width and metric == "nmse":
        inset_bounds = [0.56, 0.60, 0.41, 0.34]
    elif half_width:
        inset_bounds = [0.56, 0.08, 0.41, 0.36]
    else:
        inset_bounds = [0.51, 0.08, 0.45, 0.36]
    task, response, ylabel = METRICS[metric]
    metric_frame = frame[frame["task_kind"] == task]
    figure, axis = plt.subplots(figsize=figure_size, dpi=300)
    if half_width:
        panel_title = {
            "psnr": "Image Reconstruction",
            "ssim": "Image Reconstruction",
            "nmse": "CSI Compression",
        }[metric]
        axis.set_title(panel_title, fontsize=10, pad=3)
    for waveform in WAVEFORMS:
        observations = metric_frame[metric_frame["waveform"] == waveform]
        axis.scatter(
            observations["esnr_db"],
            observations[response],
            s=SCATTER_SIZE,
            color=COLORS[waveform],
            alpha=SCATTER_ALPHA,
            edgecolors="none",
            rasterized=True,
            zorder=1,
        )
        part = curves[curves["waveform"] == waveform]
        axis.fill_between(
            part["esnr_db"].to_numpy(),
            part["ci95_lower"].to_numpy(),
            part["ci95_upper"].to_numpy(),
            color=COLORS[waveform],
            alpha=0.10,
            linewidth=0,
            zorder=2,
        )
        axis.plot(
            part["esnr_db"],
            part["estimate"],
            color=COLORS[waveform],
            label=DISPLAY_LABELS.get(waveform, waveform),
            linewidth=0.95,
            zorder=3,
        )
    axis.plot(
        grid,
        awgn,
        color="0.40",
        linestyle="--",
        label="AWGN",
        linewidth=1.1,
        zorder=4,
    )
    axis.set_xlabel("ESNR (dB)", fontsize=axis_fontsize)
    if half_width:
        direction = r"$\uparrow$" if metric in {"psnr", "ssim"} else r"$\downarrow$"
        ylabel = f"{ylabel} {direction}"
    axis.set_ylabel(ylabel, fontsize=axis_fontsize)
    axis.set_xlim(float(grid[0]), float(grid[-1]))
    lower_y = float(curves["ci95_lower"].min())
    upper_y = float(curves["ci95_upper"].max())
    minimum_span = {"psnr": 0.25, "ssim": 0.0025, "nmse": 0.05}[metric]
    span = max(upper_y - lower_y, minimum_span)
    center_y = 0.5 * (lower_y + upper_y)
    axis.set_ylim(center_y - 0.58 * span, center_y + 0.58 * span)
    inset = axis.inset_axes(inset_bounds, zorder=10)
    center_keep = (grid >= 9.95 - 1e-9) & (grid <= 10.05 + 1e-9)
    center_curves = curves[curves["esnr_db"].between(9.95 - 1e-9, 10.05 + 1e-9)]
    for waveform in WAVEFORMS:
        part = center_curves[center_curves["waveform"] == waveform]
        inset.fill_between(
            part["esnr_db"].to_numpy(),
            part["ci95_lower"].to_numpy(),
            part["ci95_upper"].to_numpy(),
            color=COLORS[waveform],
            alpha=0.07,
            linewidth=0,
        )
        inset.plot(
            part["esnr_db"],
            part["estimate"],
            color=COLORS[waveform],
            linewidth=0.9,
        )
    inset.plot(
        grid[center_keep],
        awgn[center_keep],
        color="0.40",
        linestyle="--",
        linewidth=0.9,
    )
    inset_lower = float(center_curves["ci95_lower"].min())
    inset_upper = float(center_curves["ci95_upper"].max())
    inset_minimum_span = {"psnr": 0.05, "ssim": 0.0005, "nmse": 0.005}[metric]
    inset_span = max(inset_upper - inset_lower, inset_minimum_span)
    inset_center = 0.5 * (inset_lower + inset_upper)
    inset.set_xlim(9.95, 10.05)
    inset.set_ylim(
        inset_center - 0.56 * inset_span,
        inset_center + 0.56 * inset_span,
    )
    inset.set_xticks([9.95, 10.0, 10.05])
    inset.tick_params(
        axis="both", labelsize=inset_tick_fontsize, length=2.2, pad=1
    )
    inset_tick_labels = inset.get_xticklabels()
    inset_tick_labels[0].set_horizontalalignment("left")
    inset_tick_labels[-1].set_horizontalalignment("right")
    inset.grid(True, alpha=0.20, linewidth=0.45)
    inset.set_facecolor((1.0, 1.0, 1.0, 0.94))
    for spine in inset.spines.values():
        spine.set_color("0.35")
        spine.set_linewidth(0.6)
    axis.tick_params(axis="both", labelsize=tick_fontsize)
    axis.grid(True, alpha=0.25)
    axis.legend(
        ncol=3,
        fontsize=legend_fontsize,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        bbox_transform=figure.transFigure,
        columnspacing=0.8,
        handlelength=2.0,
    )
    if half_width:
        figure.subplots_adjust(left=0.21, right=0.95, top=0.92, bottom=0.31)
    else:
        figure.subplots_adjust(left=0.25, right=0.94, top=0.97, bottom=0.33)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format=output.suffix.lstrip("."))
    plt.close(figure)


def aggregate(
    root: Path,
    *,
    lower: float = 9.0,
    upper: float = 11.0,
    repetitions: int = 2000,
    seed: int = 20260904,
) -> Path:
    root = root.resolve()
    destination = root / "aggregated"
    analysis_dir = destination / "analysis"
    figure_dir = destination / "figures"
    half_figure_dir = destination / "figures_halfwidth"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    half_figure_dir.mkdir(parents=True, exist_ok=True)
    records, inventory, awgn_hash = _collect(root, lower, upper)
    frame = _selected_frame(records)
    inventory.to_csv(analysis_dir / "setup_inventory.csv", index=False)
    frame.to_csv(analysis_dir / "selected_measurements.csv", index=False)
    awgn_path = _discover(root)[0] / "awgn_baseline.csv"
    grid = np.linspace(lower, upper, 121)
    targets = []
    setup_targets = []
    figure_paths = []
    for metric_index, metric in enumerate(METRICS):
        curves, target, setup_target = _curves(
            frame,
            metric,
            grid,
            repetitions,
            seed + metric_index * 100_000,
        )
        curves.to_csv(analysis_dir / f"{metric}_curves.csv", index=False)
        targets.append(target)
        setup_targets.append(setup_target)
        awgn = _awgn_curve(awgn_path, metric, grid)
        output = figure_dir / f"ZF_{metric.upper()}_curve_10dB.pdf"
        _save_figure(frame, curves, awgn, metric, grid, output)
        figure_paths.append(str(output.relative_to(destination)))
        half_output = half_figure_dir / f"ZF_{metric.upper()}_curve_10dB.pdf"
        _save_figure(
            frame,
            curves,
            awgn,
            metric,
            grid,
            half_output,
            layout="half",
        )
        figure_paths.append(str(half_output.relative_to(destination)))
    pd.concat(targets, ignore_index=True).to_csv(
        analysis_dir / "values_at_10dB.csv", index=False
    )
    pd.concat(setup_targets, ignore_index=True).to_csv(
        analysis_dir / "setup_values_at_10dB.csv", index=False
    )
    manifest = {
        "status": "completed",
        "source_root": str(root),
        "bundle_id": EXPECTED_BUNDLE_ID,
        "setup_count": int(frame["ota_setup"].nunique()),
        "source_run_count": int(len(inventory)),
        "setups": sorted(frame["ota_setup"].unique().tolist()),
        "setup_photos": inventory.loc[
            inventory["photo"] != "", "photo"
        ].tolist(),
        "valid_source_records": int(inventory["valid_records"].sum()),
        "selected_records": int(len(frame)),
        "observed_fit_esnr_db": [
            float(frame["esnr_db"].min()),
            float(frame["esnr_db"].max()),
        ],
        "plot_esnr_db": [float(lower), float(upper)],
        "fit_measurements": (
            "only the first in-band captures credited by the acquisition quota "
            "for each setup, task, waveform, and requested-ESNR target"
        ),
        "curve_grid_points": int(len(grid)),
        "curve_fit": (
            "third-degree polynomial fitted separately for every fixed OTA "
            "setup and waveform, followed by an equal-weight average over setups"
        ),
        "confidence_interval": (
            "95% percentile hierarchical bootstrap interval: OTA setups are "
            "resampled and captures are resampled within each setup, waveform, "
            "and requested-ESNR target"
        ),
        "bootstrap_repetitions": int(repetitions),
        "seed": int(seed),
        "awgn_baseline": str(awgn_path.relative_to(root)),
        "awgn_baseline_sha256": awgn_hash,
        "figures": figure_paths,
        "waveforms": list(WAVEFORMS),
        "metrics": list(METRICS),
    }
    manifest_path = analysis_dir / "analysis_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--lower-esnr-db", type=float, default=9.0)
    parser.add_argument("--upper-esnr-db", type=float, default=11.0)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260904)
    args = parser.parse_args()
    if args.lower_esnr_db >= args.upper_esnr_db:
        parser.error("lower ESNR must be smaller than upper ESNR")
    if args.bootstrap_repetitions < 100:
        parser.error("bootstrap repetitions must be at least 100")
    print(
        aggregate(
            args.root,
            lower=args.lower_esnr_db,
            upper=args.upper_esnr_db,
            repetitions=args.bootstrap_repetitions,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
