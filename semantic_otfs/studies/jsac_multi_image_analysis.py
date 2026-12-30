"""Analysis for the paired multi-image JSAC benchmark."""

from __future__ import annotations

import csv
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from semantic_otfs.studies.jsac_analysis import _save_single_curve_figure
from semantic_otfs.studies.jsac_multi_image import (
    _at_snr,
    _merged_root,
    resolve_run_root,
)
from semantic_otfs.studies.jsac_new import CHANNELS, EQUALIZERS, WAVEFORMS


DISPLAY = {"raw": "OFDM"}
ALL_PAIRS = tuple(
    (WAVEFORMS[right], WAVEFORMS[left])
    for left, right in combinations(range(len(WAVEFORMS)), 2)
)


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"cannot write an empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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


def load_frame(
    config: dict,
    repository_root: str | Path,
    model_snr_db: int,
    equalizer: str,
) -> pd.DataFrame:
    repository_root = Path(repository_root).resolve()
    parts = [
        _wide(
            _merged_root(
                config,
                repository_root,
                int(model_snr_db),
                str(equalizer).upper(),
                int(scs),
            )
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
        * 24
        * int(config["trials_per_image_channel_scs"])
    )
    if len(frame) != expected:
        raise RuntimeError(
            f"incomplete multi-image frame {model_snr_db}/{equalizer}: "
            f"{len(frame)}/{expected}"
        )
    return frame


def _paired_arrays(frame: pd.DataFrame, metric: str):
    keys = ["scs_khz", "channel", "sample_id", "trial_id"]
    arrays = {}
    common_keys = None
    cluster_ids = None
    for waveform in WAVEFORMS:
        part = frame[frame["waveform"] == waveform].sort_values(keys)
        current = part[keys].reset_index(drop=True)
        if common_keys is None:
            common_keys = current
            trials_per_image = int(
                part.groupby("sample_id", observed=True)["trial_id"]
                .nunique()
                .iloc[0]
            )
            local_trial = part["trial_id"].to_numpy() % trials_per_image
            strata = (
                part["sample_id"].astype(str)
                + "/"
                + part["channel"].astype(str)
                + "/"
                + part["scs_khz"].astype(str)
            ).to_numpy()
            cluster_ids = (
                strata,
                local_trial,
            )
        elif not current.equals(common_keys):
            raise RuntimeError(f"waveform rows are not paired: {waveform}")
        arrays[waveform] = (
            part["esnr"].to_numpy(np.float64),
            part[metric].to_numpy(np.float64),
        )
    return arrays, cluster_ids, common_keys["sample_id"].astype(str).to_numpy()


def _stratified_bootstrap_counts(
    strata: np.ndarray,
    children: np.ndarray,
    repetitions: int,
    seed: int,
    device: str,
):
    """Keep every fixed stratum and resample its realization IDs in pairs."""

    import torch

    requested = str(device).lower()
    if requested == "auto":
        selected = "cuda" if torch.cuda.is_available() else "cpu"
    elif requested == "cuda":
        selected = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        selected = str(device)
    torch_device = torch.device(selected)
    strata = np.asarray(strata).astype(str).reshape(-1)
    children = np.asarray(children).astype(str).reshape(-1)
    if strata.size != children.size:
        raise ValueError("strata and realization IDs must have the same length")
    _, stratum_inverse = np.unique(strata, return_inverse=True)
    counts = torch.zeros(
        (int(repetitions), strata.size), dtype=torch.float64, device=torch_device
    )
    rng = np.random.default_rng(int(seed))
    for stratum_index in range(int(np.max(stratum_inverse)) + 1):
        rows = np.flatnonzero(stratum_inverse == stratum_index)
        _, child_inverse = np.unique(children[rows], return_inverse=True)
        child_count = int(np.max(child_inverse)) + 1
        if child_count < 2:
            raise ValueError("every bootstrap stratum needs at least two realizations")
        sampled = torch.as_tensor(
            rng.integers(
                0,
                child_count,
                size=(int(repetitions), child_count),
                dtype=np.int64,
            ),
            device=torch_device,
        )
        child_counts = torch.zeros(
            (int(repetitions), child_count),
            dtype=torch.float64,
            device=torch_device,
        )
        child_counts.scatter_add_(
            1, sampled, torch.ones_like(sampled, dtype=torch.float64)
        )
        counts[:, torch.as_tensor(rows, device=torch_device)] = child_counts[
            :, torch.as_tensor(child_inverse, device=torch_device)
        ]
    return counts, torch_device


def _bootstrap_global_cubic_contrasts(
    arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    x_grid: np.ndarray,
    repetitions: int,
    seed: int,
    device: str,
    stratified_cluster_ids: tuple[np.ndarray, np.ndarray],
    contrasts: tuple[tuple[str, str], ...],
    fit_range: tuple[float, float] | None = None,
    fixed_average_ids: np.ndarray | None = None,
) -> dict:
    """Global cubic fits with a shared paired, stratified bootstrap.

    The polynomial coordinate is centered and scaled before solving, which
    avoids the poor conditioning of raw powers around 10 or 20 dB.  Returned
    fields intentionally match the subset consumed by the canonical plot and
    contrast exporters.
    """

    import torch

    methods = tuple(arrays)
    if fixed_average_ids is None:
        fixed_average_ids = np.full(
            len(next(iter(arrays.values()))[0]), "all", dtype=object
        )
    fixed_average_ids = np.asarray(fixed_average_ids).astype(str).reshape(-1)
    if fit_range is not None:
        lower_fit, upper_fit = map(float, fit_range)
        common_fit = np.ones(len(next(iter(arrays.values()))[0]), dtype=bool)
        for x_values, _ in arrays.values():
            x_values = np.asarray(x_values, dtype=np.float64)
            common_fit &= (x_values >= lower_fit) & (x_values <= upper_fit)
        all_strata = np.asarray(stratified_cluster_ids[0]).astype(str)
        retained_strata, retained_counts = np.unique(
            all_strata[common_fit], return_counts=True
        )
        retained_strata = retained_strata[retained_counts >= 2]
        common_fit &= np.isin(all_strata, retained_strata)
        if np.count_nonzero(common_fit) < 20:
            raise RuntimeError(
                f"too few paired observations in cubic fit range {fit_range}"
            )
        arrays = {
            method: (
                np.asarray(x_values)[common_fit],
                np.asarray(y_values)[common_fit],
            )
            for method, (x_values, y_values) in arrays.items()
        }
        stratified_cluster_ids = (
            np.asarray(stratified_cluster_ids[0])[common_fit],
            np.asarray(stratified_cluster_ids[1])[common_fit],
        )
        fixed_average_ids = fixed_average_ids[common_fit]
    trial_count = len(next(iter(arrays.values()))[0])
    if any(len(x) != trial_count or len(y) != trial_count for x, y in arrays.values()):
        raise ValueError("all cubic fits must contain the same paired observations")
    counts, torch_device = _stratified_bootstrap_counts(
        *stratified_cluster_ids, repetitions, seed, device
    )
    dtype = torch.float64
    x_grid = np.asarray(x_grid, dtype=np.float64)
    center = float(np.mean(x_grid))
    scale = max(float(np.ptp(x_grid)) / 2.0, 1.0)
    grid_z = torch.as_tensor((x_grid - center) / scale, dtype=dtype, device=torch_device)
    grid_design = torch.stack(
        (torch.ones_like(grid_z), grid_z, grid_z**2, grid_z**3), dim=1
    )
    predictions = {}
    points = {}
    lowers = {}
    uppers = {}
    effective = {}
    eye = torch.eye(4, dtype=dtype, device=torch_device)[None, :, :]

    for method, (x_values, y_values) in arrays.items():
        x = torch.as_tensor(
            (np.asarray(x_values, dtype=np.float64) - center) / scale,
            dtype=dtype,
            device=torch_device,
        )
        y = torch.as_tensor(y_values, dtype=dtype, device=torch_device)
        design = torch.stack((torch.ones_like(x), x, x**2, x**3), dim=1)
        gram_rows = torch.einsum("ni,nj->nij", design, design).reshape(trial_count, 16)
        rhs_rows = design * y[:, None]
        bootstrap_prediction = torch.zeros(
            (int(repetitions), x_grid.size), dtype=dtype, device=torch_device
        )
        point_prediction = torch.zeros(x_grid.size, dtype=dtype, device=torch_device)
        average_groups = np.unique(fixed_average_ids)
        for average_group in average_groups:
            rows = np.flatnonzero(fixed_average_ids == average_group)
            row_tensor = torch.as_tensor(rows, device=torch_device)
            gram = (counts[:, row_tensor] @ gram_rows[row_tensor]).reshape(
                int(repetitions), 4, 4
            )
            rhs = counts[:, row_tensor] @ rhs_rows[row_tensor]
            ridge = (
                torch.diagonal(gram, dim1=1, dim2=2)
                .mean(dim=1)
                .clamp_min(1.0)
            )
            coefficients = torch.linalg.solve(
                gram + ridge[:, None, None] * 1e-12 * eye,
                rhs[:, :, None],
            ).squeeze(-1)
            bootstrap_prediction += coefficients @ grid_design.T

            point_design = design[row_tensor]
            point_y = y[row_tensor]
            point_gram = point_design.T @ point_design
            point_rhs = point_design.T @ point_y
            point_ridge = torch.diagonal(point_gram).mean().clamp_min(1.0)
            point_coefficients = torch.linalg.solve(
                point_gram + point_ridge * 1e-12 * eye[0], point_rhs
            )
            point_prediction += grid_design @ point_coefficients
        bootstrap_prediction /= float(len(average_groups))
        point_prediction /= float(len(average_groups))
        predictions[method] = bootstrap_prediction
        points[method] = point_prediction
        lowers[method] = torch.quantile(bootstrap_prediction, 0.025, dim=0)
        uppers[method] = torch.quantile(bootstrap_prediction, 0.975, dim=0)
        effective[method] = np.full(x_grid.size, trial_count, dtype=np.float64)

    contrast_bootstrap = torch.stack(
        [predictions[left] - predictions[right] for left, right in contrasts], dim=1
    )
    contrast_point = torch.stack(
        [points[left] - points[right] for left, right in contrasts], dim=0
    )
    interval_bootstrap = torch.mean(contrast_bootstrap, dim=-1)
    interval_point = torch.mean(contrast_point, dim=-1)

    def cpu(value):
        return value.detach().cpu().numpy()

    result = {
        "x_grid": x_grid,
        "point_predictions": {method: cpu(points[method]) for method in methods},
        "prediction_lower": {method: cpu(lowers[method]) for method in methods},
        "prediction_upper": {method: cpu(uppers[method]) for method in methods},
        "effective_samples": effective,
        "valid_grid": np.ones(x_grid.size, dtype=bool),
        "contrast": cpu(contrast_point),
        "pointwise_lower": cpu(torch.quantile(contrast_bootstrap, 0.025, dim=0)),
        "pointwise_upper": cpu(torch.quantile(contrast_bootstrap, 0.975, dim=0)),
        "interval_average": cpu(interval_point),
        "interval_average_lower": cpu(torch.quantile(interval_bootstrap, 0.025, dim=0)),
        "interval_average_upper": cpu(torch.quantile(interval_bootstrap, 0.975, dim=0)),
        "fit_method": "global cubic polynomial",
        "polynomial_degree": 3,
        "fit_range_db": None if fit_range is None else list(map(float, fit_range)),
        "fixed_average_groups": int(np.unique(fixed_average_ids).size),
    }
    del counts, predictions, contrast_bootstrap
    return result


def _holm_adjust(rows: list[dict]) -> None:
    p_values = [
        float(row["p_value_two_sided"])
        if np.isfinite(float(row["p_value_two_sided"]))
        else 1.0
        for row in rows
    ]
    order = sorted(range(len(rows)), key=lambda index: p_values[index])
    running = 0.0
    total = len(order)
    adjusted = [1.0] * total
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (total - rank) * p_values[index]))
        adjusted[index] = running
    for row, value in zip(rows, adjusted, strict=True):
        row["p_value_holm"] = value
        row["significant_holm_0p05"] = bool(value < 0.05)


def _fixed_pairwise(
    frame: pd.DataFrame,
    metric: str,
    band,
    repetitions: int,
    seed: int,
    model_snr_db: int,
    equalizer: str,
    scope: str,
    scope_value: str,
    device: str,
) -> list[dict]:
    import torch

    keys = ["sample_id", "channel", "scs_khz", "trial_id"]
    esnr = frame.pivot(index=keys, columns="waveform", values="esnr")
    values = frame.pivot(index=keys, columns="waveform", values=metric)
    esnr = esnr.loc[:, list(WAVEFORMS)]
    values = values.loc[esnr.index, list(WAVEFORMS)]
    esnr_values = esnr.to_numpy(np.float64)
    metric_values = values.to_numpy(np.float64)
    method_index = {waveform: index for index, waveform in enumerate(WAVEFORMS)}
    differences = []
    valid = []
    lower_band, upper_band = map(float, band)
    for left, right in ALL_PAIRS:
        left_index = method_index[left]
        right_index = method_index[right]
        differences.append(metric_values[:, left_index] - metric_values[:, right_index])
        valid.append(
            (esnr_values[:, left_index] >= lower_band)
            & (esnr_values[:, left_index] <= upper_band)
            & (esnr_values[:, right_index] >= lower_band)
            & (esnr_values[:, right_index] <= upper_band)
        )
    difference_matrix = np.stack(differences, axis=1)
    valid_matrix = np.stack(valid, axis=1)
    difference_matrix = np.where(valid_matrix, difference_matrix, 0.0)

    index_frame = esnr.index.to_frame(index=False)
    image_values = index_frame["sample_id"].astype(str).to_numpy()
    stratum_values = (
        index_frame["sample_id"].astype(str)
        + "/"
        + index_frame["channel"].astype(str)
        + "/"
        + index_frame["scs_khz"].astype(str)
    ).to_numpy()
    selected = torch.device(device)
    dtype = torch.float64
    rng = np.random.default_rng(int(seed))
    image_count = int(np.unique(image_values).size)
    _, stratum_inverse = np.unique(stratum_values, return_inverse=True)
    stratum_count = int(np.max(stratum_inverse)) + 1
    bootstrap_sum = torch.zeros(
        (int(repetitions), len(ALL_PAIRS)), dtype=dtype, device=selected
    )
    bootstrap_strata = torch.zeros_like(bootstrap_sum)
    point_sum = np.zeros(len(ALL_PAIRS), dtype=np.float64)
    point_strata = np.zeros(len(ALL_PAIRS), dtype=np.int64)
    for stratum_index in range(stratum_count):
        rows_for_stratum = np.flatnonzero(stratum_inverse == stratum_index)
        block_count = len(rows_for_stratum)
        sampled_blocks = rng.integers(
            0,
            block_count,
            size=(int(repetitions), block_count),
            dtype=np.int64,
        )
        sampled_blocks = torch.as_tensor(sampled_blocks, device=selected)
        block_counts = torch.zeros(
            (int(repetitions), block_count), dtype=dtype, device=selected
        )
        block_counts.scatter_add_(
            1,
            sampled_blocks,
            torch.ones_like(sampled_blocks, dtype=dtype),
        )
        stratum_difference = torch.as_tensor(
            difference_matrix[rows_for_stratum], dtype=dtype, device=selected
        )
        stratum_valid = torch.as_tensor(
            valid_matrix[rows_for_stratum], dtype=dtype, device=selected
        )
        numerator = block_counts @ stratum_difference
        denominator = block_counts @ stratum_valid
        has_data = denominator > 0.0
        bootstrap_sum += torch.where(
            has_data, numerator / denominator.clamp_min(1.0), 0.0
        )
        bootstrap_strata += has_data.to(dtype)

        point_denominator = np.sum(valid_matrix[rows_for_stratum], axis=0)
        point_has_data = point_denominator > 0
        point_numerator = np.sum(difference_matrix[rows_for_stratum], axis=0)
        point_sum[point_has_data] += (
            point_numerator[point_has_data] / point_denominator[point_has_data]
        )
        point_strata[point_has_data] += 1
    bootstrap = torch.where(
        bootstrap_strata > 0.0,
        bootstrap_sum / bootstrap_strata.clamp_min(1.0),
        torch.nan,
    ).detach().cpu().numpy()
    point_estimates = np.divide(
        point_sum,
        point_strata,
        out=np.full(len(ALL_PAIRS), np.nan, dtype=np.float64),
        where=point_strata > 0,
    )
    del bootstrap_sum, bootstrap_strata

    rows = []
    for index, (left, right) in enumerate(ALL_PAIRS):
        samples = bootstrap[:, index]
        samples = samples[np.isfinite(samples)]
        if point_strata[index] < 2 or samples.size < 2:
            mean = lower = upper = p_value = np.nan
        else:
            mean = float(point_estimates[index])
            lower, upper = map(float, np.quantile(samples, [0.025, 0.975]))
            p_value = min(
                1.0,
                2.0
                * min(
                    (np.count_nonzero(samples <= 0.0) + 1) / (samples.size + 1),
                    (np.count_nonzero(samples >= 0.0) + 1) / (samples.size + 1),
                ),
            )
        rows.append(
            {
                "model_snr_db": int(model_snr_db),
                "equalizer": equalizer,
                "scope": scope,
                "scope_value": scope_value,
                "metric": metric,
                "contrast": f"{left}-{right}",
                "mean_difference": mean,
                "ci95_lower": lower,
                "ci95_upper": upper,
                "p_value_two_sided": p_value,
                "significant_95": bool(lower > 0 or upper < 0),
                "images": image_count,
                "channel_realization_blocks": int(len(index_frame)),
                "paired_observations": int(np.count_nonzero(valid_matrix[:, index])),
                "bootstrap_unit": "channel realization within fixed image/channel/SCS strata",
            }
        )
    _holm_adjust(rows)
    return rows


def _active_plot_config(config: dict, model_snr_db: int) -> dict:
    active = dict(config)
    active["model_snr_db"] = int(model_snr_db)
    active["curve_esnr_db"] = list(
        map(float, _at_snr(config["curve_esnr_db"], model_snr_db))
    )
    active["target_esnr_db"] = list(
        map(float, _at_snr(config["target_esnr_db"], model_snr_db))
    )
    if "plot_esnr_db" in config:
        active["plot_esnr_db"] = _at_snr(config["plot_esnr_db"], model_snr_db)
    return active


def _awgn_frame(config: dict, repository_root: Path, model_snr_db: int) -> pd.DataFrame:
    path = (
        resolve_run_root(config, repository_root)
        / "measurements"
        / f"snr_{int(model_snr_db)}"
        / "awgn"
        / "metrics.csv"
    )
    long = pd.read_csv(path)
    return long.pivot(
        index=["trial_id", "condition_id", "sample_id"],
        columns="metric_name",
        values="value",
    ).reset_index().sort_values(["sample_id", "trial_id"]).reset_index(drop=True)


def _curve_rows(result: dict, model_snr: int, equalizer: str, metric: str):
    rows = []
    grid = result["x_grid"]
    for waveform in WAVEFORMS:
        for index, x_value in enumerate(grid):
            rows.append(
                {
                    "model_snr_db": int(model_snr),
                    "equalizer": equalizer,
                    "metric": metric,
                    "waveform": waveform,
                    "esnr_db": x_value,
                    "estimate": result["point_predictions"][waveform][index],
                    "ci95_lower": result["prediction_lower"][waveform][index],
                    "ci95_upper": result["prediction_upper"][waveform][index],
                    "effective_samples": result["effective_samples"][waveform][index],
                }
            )
    return rows


def _curve_contrast_rows(result: dict, model_snr: int, equalizer: str, metric: str):
    valid_grid = result["x_grid"][np.asarray(result["valid_grid"], dtype=bool)]
    rows = []
    for index, (left, right) in enumerate(ALL_PAIRS):
        rows.append(
            {
                "model_snr_db": int(model_snr),
                "equalizer": equalizer,
                "metric": metric,
                "contrast": f"{left}-{right}",
                "curve_average": result["interval_average"][index],
                "ci95_lower": result["interval_average_lower"][index],
                "ci95_upper": result["interval_average_upper"][index],
                "common_support_lower_db": float(valid_grid[0]),
                "common_support_upper_db": float(valid_grid[-1]),
                "significant_95": bool(
                    result["interval_average_lower"][index] > 0
                    or result["interval_average_upper"][index] < 0
                ),
                "bootstrap_unit": "channel realization within fixed image/channel/SCS strata",
            }
        )
    return rows


def _analyze_awgn(
    config: dict,
    repository_root: Path,
    model_snr: int,
    metric: str,
    device: str,
) -> pd.DataFrame:
    frame = _awgn_frame(config, repository_root, model_snr)
    active = _active_plot_config(config, model_snr)
    grid = np.linspace(*active["curve_esnr_db"], 121)
    x_values = frame["esnr"].to_numpy(np.float64)
    y_values = frame[metric].to_numpy(np.float64)
    result = _bootstrap_global_cubic_contrasts(
        {"AWGN": (x_values, y_values), "AWGN_copy": (x_values, y_values)},
        grid,
        int(config["bootstrap_repetitions"]),
        int(config["seed"]) + 80_000 + int(model_snr) + (metric == "ssim"),
        device,
        (
            frame["sample_id"].astype(str).to_numpy(),
            (frame["trial_id"] % int(config["awgn_trials_per_image"])).to_numpy(),
        ),
        contrasts=(("AWGN", "AWGN_copy"),),
        fit_range=tuple(map(float, active["curve_esnr_db"])),
        fixed_average_ids=frame["sample_id"].astype(str).to_numpy(),
    )
    return pd.DataFrame(
        {
            "metric": metric,
            "esnr_db": grid,
            "estimate": result["point_predictions"]["AWGN"],
            "ci95_lower": result["prediction_lower"]["AWGN"],
            "ci95_upper": result["prediction_upper"]["AWGN"],
            "effective_samples": result["effective_samples"]["AWGN"],
        }
    )


def _format_gain(row, metric: str) -> str:
    if not all(np.isfinite(float(row[key])) for key in ("mean_difference", "ci95_lower", "ci95_upper")):
        return "--"
    digits = 3 if metric == "psnr" else 4
    return (
        f"{float(row['mean_difference']):+.{digits}f} "
        f"[{float(row['ci95_lower']):+.{digits}f}, "
        f"{float(row['ci95_upper']):+.{digits}f}]"
    )


def _write_dup_tables(run_root: Path, pairwise: pd.DataFrame) -> None:
    selected = pairwise[pairwise["contrast"] == "DUP-raw"].copy()
    tables = run_root / "analysis" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for scope in ("overall", "scs", "channel"):
        selected[selected["scope"] == scope].to_csv(
            tables / f"dup_ofdm_by_{scope}.csv", index=False
        )

    lines = [
        "# Paired DUP–OFDM gains",
        "",
        "Mean differences and ordinary 95% paired, stratified channel-realization "
        "bootstrap confidence intervals after equally averaging the fixed images. "
        "All waveform pairs are retained in `analysis/pairwise/all_contrasts.csv`.",
        "-- denotes a contrast without an estimable paired gain; consult the paired-observation counts in the CSV.",
        "",
    ]
    for scope, title in (("overall", "Overall"), ("scs", "By SCS"), ("channel", "By channel")):
        lines.extend(
            [
                f"## {title}",
                "",
                "| Model SNR | Equalizer | Stratum | PSNR Δ (dB) | SSIM Δ |",
                "|---:|:---:|:---|---:|---:|",
            ]
        )
        subset = selected[selected["scope"] == scope]
        group_keys = ["model_snr_db", "equalizer", "scope_value"]
        for keys, group in subset.groupby(group_keys, sort=True):
            values = {row.metric: row for row in group.itertuples(index=False)}
            if "psnr" not in values or "ssim" not in values:
                continue
            psnr = values["psnr"]._asdict()
            ssim = values["ssim"]._asdict()
            lines.append(
                f"| {int(keys[0])} | {keys[1]} | {keys[2]} | "
                f"{_format_gain(psnr, 'psnr')} | {_format_gain(ssim, 'ssim')} |"
            )
        lines.append("")
    (tables / "dup_ofdm.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    subset = selected[selected["scope"].isin(["overall", "scs"])]
    latex = [
        r"\begin{tabular}{rrllcc}",
        r"\toprule",
        r"Model SNR & SCS & Equalizer & Scope & $\Delta$PSNR (dB) & $\Delta$SSIM \\ \midrule",
    ]
    group_keys = ["model_snr_db", "equalizer", "scope", "scope_value"]
    for keys, group in subset.groupby(group_keys, sort=True):
        values = {row.metric: row for row in group.itertuples(index=False)}
        if "psnr" not in values or "ssim" not in values:
            continue
        scs = "--" if keys[2] == "overall" else str(keys[3])
        latex.append(
            f"{int(keys[0])} & {scs} & {keys[1]} & {keys[2]} & "
            f"{_format_gain(values['psnr']._asdict(), 'psnr')} & "
            f"{_format_gain(values['ssim']._asdict(), 'ssim')} \\\\"
        )
    latex.extend([r"\bottomrule", r"\end{tabular}"])
    (tables / "dup_ofdm_by_snr_scs.tex").write_text(
        "\n".join(latex) + "\n", encoding="utf-8"
    )
    _write_paper_comparison_tables(tables, pairwise)


def _paper_gain_cell(
    pairwise: pd.DataFrame,
    *,
    model_snr_db: int,
    equalizer: str,
    scope: str,
    scope_value: str | int,
    metric: str,
    contrast: str,
) -> str:
    values = pairwise[
        (pairwise["model_snr_db"] == int(model_snr_db))
        & (pairwise["equalizer"] == equalizer)
        & (pairwise["scope"] == scope)
        & (pairwise["scope_value"].astype(str) == str(scope_value))
        & (pairwise["metric"] == metric)
        & (pairwise["contrast"] == contrast)
    ]
    if len(values) != 1:
        raise RuntimeError(
            "expected one paired contrast for "
            f"{model_snr_db}/{equalizer}/{scope}/{scope_value}/{metric}/{contrast}, "
            f"found {len(values)}"
        )
    return _format_gain(values.iloc[0], metric)


def _write_paper_comparison_tables(tables: Path, pairwise: pd.DataFrame) -> None:
    """Write the compact waveform and DUP-robustness tables requested for JSAC."""

    def cells(model_snr, scope, scope_value, contrast):
        return [
            _paper_gain_cell(
                pairwise,
                model_snr_db=model_snr,
                equalizer=equalizer,
                scope=scope,
                scope_value=scope_value,
                metric=metric,
                contrast=contrast,
            )
            for equalizer in ("ZF", "MMSE")
            for metric in ("psnr", "ssim")
        ]

    lines = [
        "# Paper comparison tables",
        "",
        "## Table X. Main waveform comparison at matched ESNR",
        "",
        "| Waveform | ZF ΔPSNR (dB) [95% CI] | ZF ΔSSIM [95% CI] | MMSE ΔPSNR (dB) [95% CI] | MMSE ΔSSIM [95% CI] |",
        "|:--|--:|--:|--:|--:|",
        "| OFDM | baseline | baseline | baseline | baseline |",
    ]
    for waveform in ("DFT-S-OFDM", "D", "P", "U", "UP", "DUP"):
        values = cells(
            10,
            "overall",
            "all channels and SCS",
            f"{waveform}-raw",
        )
        lines.append(f"| {waveform} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "*10-dB AWGN-trained model; 24 Kodak images; equal-weight average over eight channel environments and 15/30/60-kHz SCS.*",
            "",
            "## Table Y. Robustness of DUP relative to OFDM",
            "",
            "| Condition | ZF ΔPSNR (dB) [95% CI] | ZF ΔSSIM [95% CI] | MMSE ΔPSNR (dB) [95% CI] | MMSE ΔSSIM [95% CI] |",
            "|:--|--:|--:|--:|--:|",
            "| **Channel model** |  |  |  |  |",
        ]
    )
    for channel in ("TDL-A", "TDL-B", "TDL-C", "TDL-D", "TDL-E", "UMi", "UMa", "RMa"):
        values = cells(10, "channel", channel, "DUP-raw")
        lines.append(f"| {channel} | " + " | ".join(values) + " |")
    lines.append("| **Subcarrier spacing** |  |  |  |  |")
    for scs in (15, 30, 60):
        values = cells(10, "scs", scs, "DUP-raw")
        lines.append(f"| {scs} kHz | " + " | ".join(values) + " |")
    lines.append("| **Training SNR** |  |  |  |  |")
    for model_snr in (0, 10, 20):
        values = cells(
            model_snr,
            "overall",
            "all channels and SCS",
            "DUP-raw",
        )
        lines.append(f"| {model_snr} dB | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "*Channel and SCS rows use the 10-dB AWGN-trained model and average the remaining listed conditions. Training-SNR rows average all eight channel environments and all three SCS values.*",
            "",
            "*Each CI is an ordinary 95% paired, stratified channel-realization bootstrap interval after equal averaging of the 24 fixed images.*",
            "*-- denotes a contrast without an estimable paired gain; paired-observation counts are provided in the CSV.*",
        ]
    )
    (tables / "paper_comparison_tables.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def analyze(config: dict, repository_root: str | Path, device: str | None = None) -> Path:
    repository_root = Path(repository_root).resolve()
    run_root = resolve_run_root(config, repository_root)
    selected_device = str(device or config["device"])
    curve_contrasts = []
    fixed_contrasts = []
    all_awgn = {}

    for model_snr in config["model_snr_db"]:
        active = _active_plot_config(config, int(model_snr))
        grid = np.linspace(*active["curve_esnr_db"], 121)
        for metric in ("psnr", "ssim"):
            awgn = _analyze_awgn(
                config, repository_root, int(model_snr), metric, selected_device
            )
            awgn_path = run_root / "analysis" / "curves" / f"snr_{int(model_snr)}" / "awgn"
            awgn_path.mkdir(parents=True, exist_ok=True)
            awgn.to_csv(awgn_path / f"{metric}_curve.csv", index=False)
            all_awgn[(int(model_snr), metric)] = awgn

        for equalizer in EQUALIZERS:
            frame = load_frame(config, repository_root, int(model_snr), equalizer)
            for metric_index, metric in enumerate(("psnr", "ssim")):
                arrays, clusters, image_ids = _paired_arrays(frame, metric)
                result = _bootstrap_global_cubic_contrasts(
                    arrays,
                    grid,
                    int(config["bootstrap_repetitions"]),
                    int(config["seed"]) + int(model_snr) * 100 + metric_index,
                    selected_device,
                    clusters,
                    ALL_PAIRS,
                    tuple(map(float, active["curve_esnr_db"])),
                    image_ids,
                )
                curve_rows = _curve_rows(
                    result, int(model_snr), equalizer, metric
                )
                output = (
                    run_root
                    / "analysis"
                    / "curves"
                    / f"snr_{int(model_snr)}"
                    / equalizer
                )
                _write_rows(output / f"{metric}_curves.csv", curve_rows)
                curve_contrasts.extend(
                    _curve_contrast_rows(
                        result, int(model_snr), equalizer, metric
                    )
                )
                _save_single_curve_figure(
                    frame,
                    pd.DataFrame(curve_rows),
                    all_awgn[(int(model_snr), metric)],
                    active,
                    equalizer,
                    metric,
                    "PSNR (dB)" if metric == "psnr" else "SSIM",
                    run_root / "figures",
                )

            band = _at_snr(config["target_esnr_db"], int(model_snr))
            repetitions = int(config["bootstrap_repetitions"])
            for metric_index, metric in enumerate(("psnr", "ssim")):
                base_seed = (
                    int(config["seed"])
                    + int(model_snr) * 1_000
                    + (0 if equalizer == "ZF" else 500)
                    + metric_index * 100
                )
                fixed_contrasts.extend(
                    _fixed_pairwise(
                        frame,
                        metric,
                        band,
                        repetitions,
                        base_seed,
                        int(model_snr),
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
                            metric,
                            band,
                            repetitions,
                            base_seed + 10_000 + scs_index * 100,
                            int(model_snr),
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
                            metric,
                            band,
                            repetitions,
                            base_seed + 20_000 + channel_index * 100,
                            int(model_snr),
                            equalizer,
                            "channel",
                            channel,
                            selected_device,
                        )
                    )

    _write_rows(
        run_root / "analysis" / "curves" / "all_pairwise_curve_contrasts.csv",
        curve_contrasts,
    )
    pairwise_path = run_root / "analysis" / "pairwise" / "all_contrasts.csv"
    _write_rows(pairwise_path, fixed_contrasts)
    pairwise = pd.DataFrame(fixed_contrasts)
    _write_dup_tables(run_root, pairwise)
    from semantic_otfs.studies.jsac_multi_image_diagnostics import (
        generate_covariance_diagnostics,
        generate_10db_diagnostics,
    )

    diagnostic_figures = generate_10db_diagnostics(config, repository_root)
    covariance_figures = generate_covariance_diagnostics(config, repository_root)
    from scripts.analysis.plot_usrp_jsac_curve import generate_usrp_curve

    usrp_figure, usrp_manifest = generate_usrp_curve(
        run_root, analysis_subdir="usrp"
    )
    report = {
        "status": "completed",
        "completed_unix": time.time(),
        "model_snr_db": list(map(int, config["model_snr_db"])),
        "equalizers": list(EQUALIZERS),
        "scs_khz": list(map(int, config["scs_khz"])),
        "channels": list(CHANNELS),
        "waveforms": list(WAVEFORMS),
        "images": 24,
        "bootstrap_unit": "channel realization within fixed image/channel/SCS strata",
        "bootstrap_repetitions": int(config["bootstrap_repetitions"]),
        "curve_fit": (
            "third-degree polynomial restricted to the configured curve ESNR "
            "interval, fitted per fixed image and equally averaged; evaluated "
            "on the same interval"
        ),
        "diagnostic_figures": [
            str(path.relative_to(run_root)) for path in diagnostic_figures
        ],
        "covariance_figures": [
            str(path.relative_to(run_root)) for path in covariance_figures
        ],
        "usrp_figure": str(usrp_figure.relative_to(run_root)),
        "usrp_source_manifest": str(usrp_manifest.relative_to(run_root)),
        "fixed_pairwise_contrasts": int(len(fixed_contrasts)),
        "curve_pairwise_contrasts": int(len(curve_contrasts)),
        "all_pairwise_csv": str(pairwise_path.relative_to(run_root)),
    }
    manifest = run_root / "analysis" / "analysis_manifest.json"
    manifest.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    study_path = run_root / "study_manifest.json"
    study = json.loads(study_path.read_text(encoding="utf-8"))
    study["status"] = "completed"
    study["analysis"] = report
    temporary = study_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(study, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(study_path)
    return manifest
