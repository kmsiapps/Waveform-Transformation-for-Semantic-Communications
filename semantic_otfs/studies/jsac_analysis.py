"""Compact figures, tables, and pre-specified paired tests for ``jsac_new``."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from semantic_otfs.statistics import bootstrap_local_linear_contrasts
from semantic_otfs.studies.jsac_new import (
    CHANNELS,
    MECHANISM_WAVEFORMS,
    WAVEFORMS,
    resolve_run_root,
)


CONTRASTS = (
    ("U", "raw"),
    ("P", "raw"),
    ("D", "raw"),
    ("U", "P"),
    ("UP", "U"),
    ("UP", "P"),
    ("DUP", "UP"),
    ("DUP", "raw"),
    ("DFT-S-OFDM", "raw"),
)
COLORS = {
    "raw": "#202020",
    "D": "#7f7f7f",
    "P": "#d62728",
    "U": "#1f77b4",
    "UP": "#2ca02c",
    "DUP": "#9467bd",
    "DFT-S-OFDM": "#ff7f0e",
}
DISPLAY_LABELS = {"raw": "OFDM", "DFT-S-OFDM": "DFT-S-OFDM"}
SCATTER_ALPHA = 0.025
SCATTER_SIZE = 4
PAPER_SQUARE_SIDE_IN = 2.3
PAPER_CURVE_SIZE_IN = (2.5, 3.5)
CENTER_ZOOM_HALF_WIDTH_DB = 0.05
CENTER_ZOOM_MAX_PSNR_GAP_DB = 0.5


def _plot_esnr_range(config: dict, equalizer: str) -> tuple[float, float]:
    """Return the equalizer-specific publication zoom.

    The fitting grid remains wider than the displayed interval. A two-value
    ``plot_esnr_db`` keeps the compact shared configuration, while a mapping
    permits a saturated receiver such as 0-dB MMSE to use a different zoom.
    """

    configured = config.get("plot_esnr_db")
    if isinstance(configured, dict):
        configured = configured.get(str(equalizer).upper())
    if configured is not None:
        if len(configured) != 2 or float(configured[0]) >= float(configured[1]):
            raise ValueError(f"invalid plot_esnr_db: {configured}")
        return float(configured[0]), float(configured[1])
    center = float(config["model_snr_db"])
    return center - 1.0, center + 1.0


def _wide(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"measurement is incomplete: {path}")
    long = pd.read_csv(path)
    wide = long.pivot(
        index=["trial_id", "condition_id", "sample_id"],
        columns="metric_name",
        values="value",
    ).reset_index()
    split = wide["condition_id"].str.split("/", n=1, expand=True)
    wide["channel"] = split[0]
    wide["waveform"] = split[1]
    wide["channel"] = pd.Categorical(wide["channel"], CHANNELS, ordered=True)
    wide["waveform"] = pd.Categorical(wide["waveform"], WAVEFORMS, ordered=True)
    return wide.sort_values(["channel", "trial_id", "waveform"]).reset_index(drop=True)


def _frame_waveforms(frame: pd.DataFrame) -> tuple[str, ...]:
    present = set(frame["waveform"].dropna().astype(str))
    return tuple(waveform for waveform in WAVEFORMS if waveform in present)


def _available_contrasts(waveforms) -> tuple[tuple[str, str], ...]:
    available = set(waveforms)
    return tuple(
        (left, right)
        for left, right in CONTRASTS
        if left in available and right in available
    )


def _write_rows(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap_mean(values, repetitions, seed):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return np.nan, np.nan, np.nan, np.nan
    rng = np.random.default_rng(int(seed))
    sampled = rng.integers(0, values.size, size=(int(repetitions), values.size))
    means = np.mean(values[sampled], axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    p_value = min(
        1.0,
        2.0
        * min(
            (np.count_nonzero(means <= 0.0) + 1) / (means.size + 1),
            (np.count_nonzero(means >= 0.0) + 1) / (means.size + 1),
        ),
    )
    return float(np.mean(values)), float(lower), float(upper), float(p_value)


def _arrays(frame: pd.DataFrame, response: str, waveforms=None):
    output = {}
    for waveform in tuple(waveforms or _frame_waveforms(frame)):
        part = frame[frame["waveform"] == waveform].sort_values(["channel", "trial_id"])
        output[waveform] = (
            part["esnr"].to_numpy(np.float64),
            part[response].to_numpy(np.float64),
        )
    return output


def _add_center_zoom_inset(ax, curves, awgn, waveforms, config, response):
    """Add a compact center-ESNR view without rescaling the main axes."""

    center_x = float(config["model_snr_db"])
    minimum_effective_samples = float(
        config.get("curve_minimum_effective_samples", 40.0)
    )
    inset_waveforms = tuple(waveforms)
    if response == "psnr" and {"raw", "DUP"}.issubset(set(waveforms)):
        center_estimates = {}
        for waveform in ("raw", "DUP"):
            part = curves[
                (curves["waveform"] == waveform)
                & (curves["effective_samples"] >= minimum_effective_samples)
            ].sort_values("esnr_db")
            if not part.empty and part["esnr_db"].min() <= center_x <= part["esnr_db"].max():
                center_estimates[waveform] = float(
                    np.interp(center_x, part["esnr_db"], part["estimate"])
                )
        if len(center_estimates) == 2 and abs(
            center_estimates["DUP"] - center_estimates["raw"]
        ) >= CENTER_ZOOM_MAX_PSNR_GAP_DB:
            # When the end-to-end gain is already obvious, use the inset for
            # the paper's more local component question instead of allowing
            # the large OFDM gap to determine its y-axis.
            if {"UP", "DUP"}.issubset(set(waveforms)):
                inset_waveforms = ("UP", "DUP")
    lower_x = center_x - CENTER_ZOOM_HALF_WIDTH_DB
    upper_x = center_x + CENTER_ZOOM_HALF_WIDTH_DB
    # Decimal grid points such as 0.05 can be stored as 0.0500000000000002.
    # Include a tiny numerical margin and let the exact axis limit clip it.
    boundary_tolerance = 1e-9
    selection_lower = lower_x - boundary_tolerance
    selection_upper = upper_x + boundary_tolerance
    inset = ax.inset_axes([0.51, 0.08, 0.45, 0.36], zorder=10)

    for waveform in inset_waveforms:
        part = curves[
            (curves["waveform"] == waveform)
            & (curves["effective_samples"] >= minimum_effective_samples)
            & curves["esnr_db"].between(selection_lower, selection_upper)
        ]
        if part.empty:
            continue
        inset.fill_between(
            part["esnr_db"].to_numpy(),
            part["ci95_lower"].to_numpy(),
            part["ci95_upper"].to_numpy(),
            color=COLORS[waveform],
            alpha=0.07,
            linewidth=0,
            zorder=1,
        )
        inset.plot(
            part["esnr_db"],
            part["estimate"],
            color=COLORS[waveform],
            lw=0.9,
            zorder=2,
        )

    visible = curves[
        curves["esnr_db"].between(selection_lower, selection_upper)
        & (curves["effective_samples"] >= minimum_effective_samples)
        & curves["waveform"].isin(inset_waveforms)
    ]
    if visible.empty:
        inset.remove()
        return None

    visible_awgn = awgn[
        awgn["esnr_db"].between(selection_lower, selection_upper)
        & (awgn["effective_samples"] >= minimum_effective_samples)
    ]
    if not visible_awgn.empty:
        inset.plot(
            visible_awgn["esnr_db"],
            visible_awgn["estimate"],
            color="0.40",
            linestyle="--",
            lw=0.9,
            zorder=3,
        )

    lower_y = float(visible["ci95_lower"].min())
    upper_y = float(visible["ci95_upper"].max())
    span = max(upper_y - lower_y, 1e-12)
    minimum_span = 0.05 if response == "psnr" else 0.0005
    padded_span = max(1.12 * span, minimum_span)
    center_y = 0.5 * (lower_y + upper_y)
    inset.set_xlim(lower_x, upper_x)
    inset.set_ylim(
        center_y - 0.5 * padded_span,
        center_y + 0.5 * padded_span,
    )
    inset.set_xticks([lower_x, center_x, upper_x])
    from matplotlib.ticker import MaxNLocator

    inset.yaxis.set_major_locator(MaxNLocator(nbins=3))
    inset.tick_params(axis="both", labelsize=5.2, length=2, pad=1)
    inset.grid(True, alpha=0.20, linewidth=0.45)
    inset.set_facecolor((1.0, 1.0, 1.0, 0.94))
    for spine in inset.spines.values():
        spine.set_color("0.35")
        spine.set_linewidth(0.6)
    return inset


def _save_single_curve_figure(
    frame: pd.DataFrame,
    curves: pd.DataFrame,
    awgn: pd.DataFrame,
    config: dict,
    equalizer: str,
    response: str,
    ylabel: str,
    figure_dir: Path,
) -> Path:
    """Save the one canonical scatter/curve/CI/AWGN paper PDF."""

    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    waveforms = _frame_waveforms(frame)
    minimum_effective_samples = float(
        config.get("curve_minimum_effective_samples", 40.0)
    )
    scatter_alpha = float(config.get("curve_scatter_alpha", SCATTER_ALPHA))
    scatter_size = float(config.get("curve_scatter_size", SCATTER_SIZE))
    lower_x, upper_x = _plot_esnr_range(config, equalizer)
    # Match the dimensions and typography of the immutable JSAC reference PDF.
    fig, ax = plt.subplots(figsize=PAPER_CURVE_SIZE_IN, dpi=300)
    for waveform in waveforms:
        observations = frame[
            (frame["waveform"] == waveform)
            & frame["esnr"].between(lower_x, upper_x)
        ]
        ax.scatter(
            observations["esnr"],
            observations[response],
            s=scatter_size,
            color=COLORS[waveform],
            alpha=scatter_alpha,
            edgecolors="none",
            rasterized=True,
            zorder=1,
        )
        part = curves[curves["waveform"] == waveform]
        part = part[part["effective_samples"] >= minimum_effective_samples]
        ax.fill_between(
            part["esnr_db"].to_numpy(),
            part["ci95_lower"].to_numpy(),
            part["ci95_upper"].to_numpy(),
            color=COLORS[waveform],
            alpha=0.10,
            linewidth=0,
            zorder=2,
        )
        ax.plot(
            part["esnr_db"],
            part["estimate"],
            color=COLORS[waveform],
            label=DISPLAY_LABELS.get(waveform, waveform),
            lw=0.95,
            zorder=3,
        )
    awgn = awgn[awgn["effective_samples"] >= minimum_effective_samples]
    ax.plot(
        awgn["esnr_db"],
        awgn["estimate"],
        color="0.40",
        linestyle="--",
        label="AWGN",
        lw=1.1,
        zorder=4,
    )
    ax.set_xlabel("ESNR (dB)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(lower_x, upper_x)
    visible_curves = curves[
        curves["esnr_db"].between(lower_x, upper_x)
        & (curves["effective_samples"] >= minimum_effective_samples)
    ]
    if not visible_curves.empty:
        lower_y = float(visible_curves["ci95_lower"].min())
        upper_y = float(visible_curves["ci95_upper"].max())
        span = max(upper_y - lower_y, 1e-12)
        minimum_span = 0.25 if response == "psnr" else 0.0025
        padded_span = max(1.16 * span, minimum_span)
        center_y = 0.5 * (lower_y + upper_y)
        plot_lower_y = center_y - 0.5 * padded_span
        plot_upper_y = center_y + 0.5 * padded_span
        ax.set_ylim(plot_lower_y, plot_upper_y)

        visible_awgn = awgn[awgn["esnr_db"].between(lower_x, upper_x)]
        if not visible_awgn.empty:
            awgn_lower = float(visible_awgn["estimate"].min())
            awgn_upper = float(visible_awgn["estimate"].max())
            if awgn_lower > plot_upper_y or awgn_upper < plot_lower_y:
                digits = 1 if response == "psnr" else 3
                direction = "↑" if awgn_lower > plot_upper_y else "↓"
                ax.text(
                    0.98,
                    0.98,
                    f"AWGN {awgn_lower:.{digits}f}–{awgn_upper:.{digits}f} {direction}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=6,
                    color="0.35",
                    bbox={
                        "boxstyle": "round,pad=0.15",
                        "fc": "white",
                        "ec": "0.8",
                        "alpha": 0.9,
                    },
                )
    _add_center_zoom_inset(
        ax,
        curves,
        awgn,
        waveforms,
        config,
        response,
    )
    ax.tick_params(axis="both", labelsize=7)
    ax.grid(True, alpha=0.25)
    ax.legend(
        ncol=3,
        fontsize=7,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        columnspacing=1.0,
        handlelength=2.2,
    )
    fig.subplots_adjust(bottom=0.33)
    model_snr = int(config["model_snr_db"])
    output = figure_dir / f"{equalizer}_{response.upper()}_curve_{model_snr}dB.pdf"
    fig.savefig(output, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return output


def _save_symbol_covariance_q_figure(
    config: dict, repository_root: str | Path, figure_dir: Path
) -> Path | None:
    """Recreate the channel-profile panel from its Hessian study artifacts.

    This panel characterizes the semantic latent and decoder, not the radio
    channel. Consequently the TR 38.901 rerun does not change its estimand.
    The source profiles are exported as CSV beside the new-study analyses.
    """

    repository_root = Path(repository_root).resolve()
    model_snr = int(config["model_snr_db"])
    run_root = resolve_run_root(config, repository_root)
    configured = config.get(
        "hessian_profile_run", "results/studies/jsac/hessian/20260320_192132"
    )
    source_root = repository_root / configured
    artifact_path = source_root / "artifacts.npz"
    if model_snr == 10 and artifact_path.is_file():
        with np.load(artifact_path) as artifacts:
            profiles = pd.DataFrame(
                {
                    "channel_index": np.arange(
                        artifacts["norm_hessian_profile"].size
                    ),
                    "q_vulnerability": artifacts["norm_hessian_profile"],
                    "symbol_covariance": artifacts["norm_cov_profile"],
                    "permuted_symbol_covariance": artifacts[
                        "norm_permuted_cov_profile"
                    ],
                }
            )
    else:
        q_path = (
            run_root
            / "analysis"
            / "diagnostics"
            / "ZF"
            / "q_channel_profile.csv"
        )
        if not q_path.is_file():
            return None
        q_profile = np.loadtxt(q_path, delimiter=",").reshape(-1)
        symbol_root = Path(
            config.get(
                "semantic_symbol_root",
                str(repository_root / "semantic_symbols"),
            )
        )
        symbol_path = symbol_root / f"imgnt_{model_snr}dB_o25|sym_kodak.npy"
        if not symbol_path.is_file():
            raise FileNotFoundError(
                f"model-matched semantic symbols are missing: {symbol_path}"
            )
        symbols = np.asarray(
            np.load(symbol_path, mmap_mode="r")[:16], dtype=np.complex64
        )
        components = np.concatenate((symbols.real, symbols.imag), axis=-1)

        def covariance_profile(values):
            batch, height, width, channels = values.shape
            flattened = values.reshape(batch, height * width, channels)
            centered = flattened - np.mean(flattened, axis=0, keepdims=True)
            spatial_mean = np.mean(centered, axis=1)
            target = centered[:, :, 0]
            covariance = np.einsum(
                "bd,bp->pd", spatial_mean, target, optimize=True
            ) / float(batch)
            profile = np.mean(np.abs(covariance), axis=0)
            profile[0] = 0.0
            return profile

        covariance = covariance_profile(components)
        rng = np.random.default_rng(int(config["seed"]) + model_snr)
        permuted = np.empty_like(components)
        for index, value in enumerate(components):
            order = rng.permutation(value.size)
            permuted[index] = value.reshape(-1)[order].reshape(value.shape)
        permuted_covariance = covariance_profile(permuted)
        q_profile = np.asarray(q_profile, dtype=np.float64)
        q_profile[0] = 0.0

        def mean_normalize(values):
            return values / max(float(np.mean(values)), 1e-12)

        profiles = pd.DataFrame(
            {
                "channel_index": np.arange(q_profile.size),
                "q_vulnerability": mean_normalize(q_profile),
                "symbol_covariance": mean_normalize(covariance),
                "permuted_symbol_covariance": mean_normalize(
                    permuted_covariance
                ),
            }
        )
    output_csv = run_root / "analysis" / "diagnostics" / "symbol_covariance_vs_q.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    profiles.to_csv(output_csv, index=False)

    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(
        figsize=(PAPER_SQUARE_SIDE_IN, PAPER_SQUARE_SIDE_IN), dpi=300
    )
    fig.subplots_adjust(left=0.22, right=0.96, bottom=0.20, top=0.96)
    ax.set_box_aspect(1)
    channels = profiles["channel_index"]
    ax.plot(
        channels,
        profiles["q_vulnerability"],
        "-",
        color="tab:red",
        lw=1.8,
        label="Hessian" if model_snr == 10 else "Q vulnerability",
    )
    ax.plot(
        channels,
        profiles["symbol_covariance"],
        color="tab:blue",
        lw=2.1,
        linestyle=(0, (1.0, 1.1)),
        label="Input 2nd-order stats.",
    )
    ax.plot(
        channels,
        profiles["permuted_symbol_covariance"],
        color="tab:green",
        lw=1.7,
        linestyle="-.",
        marker="o",
        markersize=2.2,
        markevery=12,
        label="Permuted 2nd-order stats.",
    )
    ax.set_xlabel("Channel index")
    ax.set_ylabel("Normalized magnitude")
    ax.set_ylim(bottom=0.0)
    ax.tick_params(labelsize=7)
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    output = figure_dir / f"Symbol_Covariance_vs_Q_{model_snr}dB.pdf"
    fig.savefig(output)
    plt.close(fig)
    return output


def _save_hessian_q_vulnerability_figure(
    config: dict, repository_root: str | Path, figure_dir: Path
) -> Path | None:
    """Recreate the paper's representative decoder-vulnerability matrix.

    The Hessian is a semantic-codec diagnostic and is therefore reused from
    the dedicated, reproducible 10-dB Hessian study rather than recomputed for
    every radio-channel run.  The matrix values are exported beside the new
    study so the PDF has an explicit, local data dependency.
    """

    repository_root = Path(repository_root).resolve()
    model_snr = int(config["model_snr_db"])
    run_root = resolve_run_root(config, repository_root)
    configured = config.get(
        "hessian_profile_run", "results/studies/jsac/hessian/20260320_192132"
    )
    artifact_path = repository_root / configured / "artifacts.npz"
    if model_snr == 10 and artifact_path.is_file():
        with np.load(artifact_path) as artifacts:
            if "raw_hessian_map" not in artifacts.files:
                raise KeyError(f"raw_hessian_map is missing from {artifact_path}")
            q_map = np.asarray(artifacts["raw_hessian_map"], dtype=np.float64)
    else:
        q_path = (
            run_root
            / "analysis"
            / "diagnostics"
            / "ZF"
            / "q_diagonal_map.csv"
        )
        if not q_path.is_file():
            return None
        q_map = np.loadtxt(q_path, delimiter=",")
    output_csv = (
        run_root / "analysis" / "diagnostics" / "hessian_q_vulnerability.csv"
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_csv, q_map, delimiter=",")

    from semantic_otfs.plotting.hessian_core import _save_hessian_square_pdf

    figure_dir.mkdir(parents=True, exist_ok=True)
    return _save_hessian_square_pdf(
        figure_dir / f"Hessian_Q_Vulnerability_{model_snr}dB.pdf",
        q_map,
        log_scale=False,
    )


def analyze_single(config: dict, repository_root: str | Path, equalizer: str):
    root = resolve_run_root(config, repository_root)
    frame = _wide(root / "measurements" / "single" / equalizer / "metrics.csv")
    waveforms = _frame_waveforms(frame)
    expected_per_waveform = len(CHANNELS) * int(config["single_trials_per_channel"])
    counts = frame.groupby("waveform", observed=True).size().to_dict()
    incomplete = {
        waveform: int(counts.get(waveform, 0))
        for waveform in waveforms
        if int(counts.get(waveform, 0)) != expected_per_waveform
    }
    if not waveforms or incomplete:
        raise RuntimeError(
            f"{equalizer} single study incomplete; expected {expected_per_waveform} "
            f"rows per waveform, found {incomplete}"
        )
    contrasts = _available_contrasts(waveforms)
    grid = np.linspace(*map(float, config["curve_esnr_db"]), 121)
    analysis_dir = root / "analysis" / "single" / equalizer
    analysis_dir.mkdir(parents=True, exist_ok=True)

    for response, ylabel in (("psnr", "PSNR (dB)"), ("ssim", "SSIM")):
        result = bootstrap_local_linear_contrasts(
            _arrays(frame, response, waveforms),
            grid,
            float(config["local_linear_bandwidth_db"]),
            repetitions=int(config["bootstrap_repetitions"]),
            seed=int(config["seed"]) + (0 if response == "psnr" else 1),
            device=config["device"],
            contrasts=contrasts,
        )
        curve_rows = []
        for waveform in waveforms:
            for index, x in enumerate(grid):
                curve_rows.append(
                    {
                        "equalizer": equalizer,
                        "metric": response,
                        "waveform": waveform,
                        "esnr_db": x,
                        "estimate": result["point_predictions"][waveform][index],
                        "ci95_lower": result["prediction_lower"][waveform][index],
                        "ci95_upper": result["prediction_upper"][waveform][index],
                        "effective_samples": result["effective_samples"][waveform][index],
                    }
                )
        _write_rows(analysis_dir / f"{response}_curves.csv", curve_rows)
        valid_grid = grid[np.asarray(result["valid_grid"], dtype=bool)]
        contrast_rows = []
        for index, (left, right) in enumerate(contrasts):
            contrast_rows.append(
                {
                    "equalizer": equalizer,
                    "metric": response,
                    "contrast": f"{left}-{right}",
                    "curve_average": result["interval_average"][index],
                    "ci95_lower": result["interval_average_lower"][index],
                    "ci95_upper": result["interval_average_upper"][index],
                    "common_support_lower_db": float(valid_grid[0]),
                    "common_support_upper_db": float(valid_grid[-1]),
                    "significant": bool(
                        result["interval_average_lower"][index] > 0
                        or result["interval_average_upper"][index] < 0
                    ),
                    "adjustment": "none (pre-specified paired contrasts)",
                }
            )
        _write_rows(analysis_dir / f"{response}_paired_contrasts.csv", contrast_rows)

        pointwise_rows = []
        for contrast_index, (left, right) in enumerate(contrasts):
            for grid_index, x in enumerate(grid):
                if not bool(result["valid_grid"][grid_index]):
                    continue
                lower = result["pointwise_lower"][contrast_index, grid_index]
                upper = result["pointwise_upper"][contrast_index, grid_index]
                pointwise_rows.append(
                    {
                        "equalizer": equalizer,
                        "metric": response,
                        "contrast": f"{left}-{right}",
                        "esnr_db": x,
                        "difference": result["contrast"][contrast_index, grid_index],
                        "ci95_lower": lower,
                        "ci95_upper": upper,
                        "significant": bool(lower > 0 or upper < 0),
                        "adjustment": "none (pre-specified paired contrasts)",
                    }
                )
        _write_rows(
            analysis_dir / f"{response}_paired_contrast_curves.csv",
            pointwise_rows,
        )

        awgn_path = root / "analysis" / "awgn" / f"{response}_curve.csv"
        if awgn_path.exists():
            _save_single_curve_figure(
                frame,
                pd.DataFrame(curve_rows),
                pd.read_csv(awgn_path),
                config,
                equalizer,
                response,
                ylabel,
                root / "figures",
            )


def _method_summary(frame, metric, band, repetitions, seed):
    rows = []
    for index, waveform in enumerate(_frame_waveforms(frame)):
        part = frame[
            (frame["waveform"] == waveform)
            & frame["esnr"].between(float(band[0]), float(band[1]))
        ]
        image_means = part.groupby("sample_id", observed=True)[metric].mean().to_numpy()
        mean, lower, upper, _ = _bootstrap_mean(image_means, repetitions, seed + index)
        rows.append(
            {
                "metric": metric,
                "waveform": waveform,
                "mean": mean,
                "between_image_std": float(np.std(image_means, ddof=1)),
                "ci95_lower": lower,
                "ci95_upper": upper,
                "images": int(image_means.size),
                "observations_in_band": int(len(part)),
            }
        )
    return rows


def _realization_summary(frame, metric, band, repetitions, seed):
    rows = []
    for index, waveform in enumerate(_frame_waveforms(frame)):
        part = frame[
            (frame["waveform"] == waveform)
            & frame["esnr"].between(float(band[0]), float(band[1]))
        ]
        values = part[metric].to_numpy()
        mean, lower, upper, _ = _bootstrap_mean(values, repetitions, seed + index)
        rows.append(
            {
                "metric": metric,
                "waveform": waveform,
                "mean": mean,
                "realization_std": float(np.std(values, ddof=1)),
                "ci95_lower": lower,
                "ci95_upper": upper,
                "observations_in_band": int(len(values)),
            }
        )
    return rows


def _paired_image_contrasts(frame, metric, band, repetitions, seed):
    rows = []
    keys = ["sample_id", "channel", "trial_id"]
    for index, (left, right) in enumerate(
        _available_contrasts(_frame_waveforms(frame))
    ):
        lhs = frame[frame["waveform"] == left][keys + ["esnr", metric]].rename(
            columns={"esnr": "esnr_left", metric: "value_left"}
        )
        rhs = frame[frame["waveform"] == right][keys + ["esnr", metric]].rename(
            columns={"esnr": "esnr_right", metric: "value_right"}
        )
        paired = lhs.merge(rhs, on=keys, how="inner")
        paired = paired[
            paired["esnr_left"].between(*map(float, band))
            & paired["esnr_right"].between(*map(float, band))
        ]
        paired["difference"] = paired["value_left"] - paired["value_right"]
        image_differences = paired.groupby("sample_id", observed=True)["difference"].mean().to_numpy()
        bootstrap_units = (
            image_differences
            if image_differences.size >= 2
            else paired["difference"].to_numpy()
        )
        mean, lower, upper, p_value = _bootstrap_mean(
            bootstrap_units, repetitions, seed + index
        )
        rows.append(
            {
                "metric": metric,
                "contrast": f"{left}-{right}",
                "mean_difference": mean,
                "ci95_lower": lower,
                "ci95_upper": upper,
                "p_value_two_sided": p_value,
                "significant": bool(lower > 0 or upper < 0),
                "images": int(image_differences.size),
                "bootstrap_unit": "image" if image_differences.size >= 2 else "paired channel realization",
                "paired_observations": int(len(paired)),
                "adjustment": "none (pre-specified paired contrasts)",
            }
        )
    return rows


def analyze_kodak(config: dict, repository_root: str | Path, equalizer: str):
    root = resolve_run_root(config, repository_root)
    frame = _wide(root / "measurements" / "kodak" / equalizer / "metrics.csv")
    waveforms = _frame_waveforms(frame)
    expected_per_waveform = (
        len(CHANNELS) * 24 * int(config["kodak_trials_per_image_channel"])
    )
    counts = frame.groupby("waveform", observed=True).size().to_dict()
    incomplete = {
        waveform: int(counts.get(waveform, 0))
        for waveform in waveforms
        if int(counts.get(waveform, 0)) != expected_per_waveform
    }
    if not waveforms or incomplete:
        raise RuntimeError(
            f"{equalizer} Kodak study incomplete; expected {expected_per_waveform} "
            f"rows per waveform, found {incomplete}"
        )
    output = root / "analysis" / "kodak" / equalizer
    repetitions = int(config["bootstrap_repetitions"])
    band = config["target_esnr_db"]
    summary = []
    contrasts = []
    for offset, metric in enumerate(("psnr", "ssim")):
        summary.extend(_method_summary(frame, metric, band, repetitions, config["seed"] + 100 + offset))
        contrasts.extend(
            _paired_image_contrasts(frame, metric, band, repetitions, config["seed"] + 200 + offset)
        )
    _write_rows(output / "summary.csv", summary)
    _write_rows(output / "paired_contrasts.csv", contrasts)
    _write_latex_table(output / "summary.tex", summary, equalizer, band)


def _write_latex_table(path, rows, equalizer, band):
    by_key = {(row["metric"], row["waveform"]): row for row in rows}
    lines = [
        r"\begin{tabular}{lcc}",
        r"\toprule",
        rf"Waveform & PSNR (dB), 95\% CI & SSIM, 95\% CI \\ \midrule",
    ]
    waveforms = tuple(
        waveform
        for waveform in WAVEFORMS
        if ("psnr", waveform) in by_key and ("ssim", waveform) in by_key
    )
    for waveform in waveforms:
        p = by_key[("psnr", waveform)]
        s = by_key[("ssim", waveform)]
        label = DISPLAY_LABELS.get(waveform, waveform)
        lines.append(
            f"{label} & {p['mean']:.3f} [{p['ci95_lower']:.3f}, {p['ci95_upper']:.3f}] "
            f"& {s['mean']:.4f} [{s['ci95_lower']:.4f}, {s['ci95_upper']:.4f}] \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            f"% {equalizer}; ESNR in [{float(band[0]):.1f}, {float(band[1]):.1f}] dB; image-bootstrap 95% CI.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_scs(config: dict, repository_root: str | Path):
    root = resolve_run_root(config, repository_root)
    stage = {15: root / "measurements" / "single" / "ZF" / "metrics.csv"}
    stage.update(
        {
            int(scs): root / "measurements" / f"scs_{int(scs)}khz" / "ZF" / "metrics.csv"
            for scs in config["scs_khz"]
            if int(scs) != 15
        }
    )
    frames = {scs: _wide(path) for scs, path in stage.items()}
    band = config["target_esnr_db"]
    repetitions = int(config["bootstrap_repetitions"])
    summary = []
    contrasts = []
    for scs, frame in frames.items():
        for metric in ("psnr", "ssim"):
            for row in _realization_summary(frame, metric, band, repetitions, config["seed"] + scs):
                row["scs_khz"] = scs
                summary.append(row)
            for row in _paired_image_contrasts(
                frame.assign(sample_id="representative_image"),
                metric,
                band,
                repetitions,
                config["seed"] + 2 * scs,
            ):
                row["scs_khz"] = scs
                contrasts.append(row)
    output = root / "analysis" / "scs"
    _write_rows(output / "summary.csv", summary)
    _write_rows(output / "waveform_paired_contrasts.csv", contrasts)
    _write_scs_latex(output / "summary.tex", summary, band)


def _write_scs_latex(path, rows, band):
    values = {
        (row["scs_khz"], row["metric"], row["waveform"]): row for row in rows
    }
    scs_values = sorted({row["scs_khz"] for row in rows})
    lines = [r"\begin{tabular}{ll" + "c" * len(scs_values) + "}", r"\toprule"]
    lines.append("Metric & Waveform & " + " & ".join(f"{scs} kHz" for scs in scs_values) + r" \\ \midrule")
    for metric in ("psnr", "ssim"):
        waveforms = tuple(
            waveform
            for waveform in WAVEFORMS
            if all((scs, metric, waveform) in values for scs in scs_values)
        )
        for waveform in waveforms:
            formatted = []
            for scs in scs_values:
                row = values[(scs, metric, waveform)]
                digits = 3 if metric == "psnr" else 4
                formatted.append(
                    f"{row['mean']:.{digits}f} "
                    f"[{row['ci95_lower']:.{digits}f}, {row['ci95_upper']:.{digits}f}]"
                )
            label = DISPLAY_LABELS.get(waveform, waveform)
            lines.append(f"{metric.upper()} & {label} & " + " & ".join(formatted) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            f"% ESNR in [{float(band[0]):.1f}, {float(band[1]):.1f}] dB; realization-bootstrap 95% CI.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _markdown_table(headers, rows):
    output = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    output.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return output


def _ci_cell(row, metric, mean_column):
    digits = 3 if metric == "psnr" else 4
    return (
        f"{float(row[mean_column]):.{digits}f} "
        f"[{float(row['ci95_lower']):.{digits}f}, "
        f"{float(row['ci95_upper']):.{digits}f}]"
    )


def _at_esnr(frame, esnr_db, group):
    selected = []
    for _, part in frame.groupby(group, observed=True, sort=False):
        index = (part["esnr_db"] - float(esnr_db)).abs().idxmin()
        selected.append(part.loc[index])
    return pd.DataFrame(selected)


def _paired_markdown_rows(frame, mean_column, include_p_value):
    values = {
        (str(row["metric"]), str(row["contrast"])): row
        for _, row in frame.iterrows()
    }
    rows = []
    for left, right in CONTRASTS:
        name = f"{left}-{right}"
        if ("psnr", name) not in values or ("ssim", name) not in values:
            continue
        psnr = values[("psnr", name)]
        ssim = values[("ssim", name)]
        row = [
            f"{DISPLAY_LABELS.get(left, left)} - {DISPLAY_LABELS.get(right, right)}",
            _ci_cell(psnr, "psnr", mean_column),
        ]
        if include_p_value:
            row.append(f"{float(psnr['p_value_two_sided']):.4g}")
        else:
            row.append("yes" if bool(psnr["significant"]) else "no")
        row.append(_ci_cell(ssim, "ssim", mean_column))
        if include_p_value:
            row.append(f"{float(ssim['p_value_two_sided']):.4g}")
        else:
            row.append("yes" if bool(ssim["significant"]) else "no")
        rows.append(row)
    return rows


def _method_markdown_rows(frame, std_column=None):
    values = {
        (str(row["metric"]), str(row["waveform"])): row
        for _, row in frame.iterrows()
    }
    rows = []
    for waveform in WAVEFORMS:
        if ("psnr", waveform) not in values or ("ssim", waveform) not in values:
            continue
        psnr = values[("psnr", waveform)]
        ssim = values[("ssim", waveform)]
        row = [
            DISPLAY_LABELS.get(waveform, waveform),
            _ci_cell(psnr, "psnr", "mean"),
        ]
        if std_column:
            row.append(f"{float(psnr[std_column]):.3f}")
        row.append(_ci_cell(ssim, "ssim", "mean"))
        if std_column:
            row.append(f"{float(ssim[std_column]):.4f}")
        rows.append(row)
    return rows


def write_statistical_report(config: dict, repository_root: str | Path) -> Path:
    """Create the concise paper-facing statistical report from retained CSVs."""

    root = resolve_run_root(config, Path(repository_root).resolve())
    model_snr = float(config["model_snr_db"])
    band = config.get("target_esnr_db", [model_snr - 0.5, model_snr + 0.5])
    lines = [
        f"# Statistical comparison ({model_snr:g} dB semantic model)",
        "",
        "The estimand is a user drawn uniformly from TDL-A--E, UMi, UMa, and RMa. "
        "All waveform contrasts reuse the same global trial IDs, channel realizations, "
        "and noise seeds. Intervals are ordinary 95% paired-bootstrap intervals for "
        "pre-specified contrasts; no multiplicity correction is applied.",
        "",
        "The curve analysis uses a fixed-bandwidth local-linear conditional-mean "
        "smoother. Its intervals quantify uncertainty in the fitted mean, not the "
        "spread of individual received images.",
    ]

    for equalizer in ("ZF", "MMSE"):
        directory = root / "analysis" / "single" / equalizer
        curve_paths = {
            metric: directory / f"{metric}_curves.csv"
            for metric in ("psnr", "ssim")
        }
        if not all(path.is_file() for path in curve_paths.values()):
            continue
        selected = {
            metric: {
                str(row["waveform"]): row
                for _, row in _at_esnr(
                    pd.read_csv(path), model_snr, "waveform"
                ).iterrows()
            }
            for metric, path in curve_paths.items()
        }
        method_rows = []
        for waveform in WAVEFORMS:
            if waveform not in selected["psnr"] or waveform not in selected["ssim"]:
                continue
            psnr = selected["psnr"][waveform]
            ssim = selected["ssim"][waveform]
            method_rows.append(
                [
                    DISPLAY_LABELS.get(waveform, waveform),
                    _ci_cell(psnr, "psnr", "estimate"),
                    _ci_cell(ssim, "ssim", "estimate"),
                    f"{float(psnr['effective_samples']):.0f}",
                ]
            )
        lines.extend(
            [
                "",
                f"## Single-image multi-channel: {equalizer}",
                "",
                f"Conditional means at ESNR = {model_snr:g} dB:",
                "",
                *_markdown_table(
                    ["Waveform", "PSNR [95% CI]", "SSIM [95% CI]", "Effective N"],
                    method_rows,
                ),
            ]
        )

        pointwise = []
        for metric in ("psnr", "ssim"):
            path = directory / f"{metric}_paired_contrast_curves.csv"
            if path.is_file():
                pointwise.append(_at_esnr(pd.read_csv(path), model_snr, "contrast"))
        if len(pointwise) == 2:
            rows = _paired_markdown_rows(
                pd.concat(pointwise, ignore_index=True), "difference", False
            )
            lines.extend(
                [
                    "",
                    f"Paired differences at ESNR = {model_snr:g} dB (left minus right):",
                    "",
                    *_markdown_table(
                        [
                            "Contrast",
                            "Delta PSNR [95% CI]",
                            "Sig.",
                            "Delta SSIM [95% CI]",
                            "Sig.",
                        ],
                        rows,
                    ),
                ]
            )

        interval_frames = []
        for metric in ("psnr", "ssim"):
            path = directory / f"{metric}_paired_contrasts.csv"
            if path.is_file():
                interval_frames.append(pd.read_csv(path))
        if len(interval_frames) == 2:
            interval_frame = pd.concat(interval_frames, ignore_index=True)
            rows = _paired_markdown_rows(
                interval_frame, "curve_average", False
            )
            if {
                "common_support_lower_db",
                "common_support_upper_db",
            }.issubset(interval_frame.columns):
                support = (
                    f"[{float(interval_frame['common_support_lower_db'].max()):g}, "
                    f"{float(interval_frame['common_support_upper_db'].min()):g}] dB"
                )
            else:
                support = "the retained common-support grid"
            lines.extend(
                [
                    "",
                    f"Average paired difference over {support}:",
                    "",
                    *_markdown_table(
                        [
                            "Contrast",
                            "Mean Delta PSNR [95% CI]",
                            "Sig.",
                            "Mean Delta SSIM [95% CI]",
                            "Sig.",
                        ],
                        rows,
                    ),
                ]
            )

    kodak_root = root / "analysis" / "kodak"
    if kodak_root.is_dir():
        lines.extend(
            [
                "",
                "## Multiple-image multi-channel (Kodak)",
                "",
                f"Both members of a pair must lie in ESNR "
                f"[{float(band[0]):g}, {float(band[1]):g}] dB. "
                "The bootstrap unit is the image.",
            ]
        )
        for equalizer in ("ZF", "MMSE"):
            directory = kodak_root / equalizer
            summary_path = directory / "summary.csv"
            contrast_path = directory / "paired_contrasts.csv"
            if not summary_path.is_file():
                continue
            lines.extend(
                [
                    "",
                    f"### {equalizer}: image-level summary",
                    "",
                    *_markdown_table(
                        [
                            "Waveform",
                            "PSNR [95% CI]",
                            "Image SD",
                            "SSIM [95% CI]",
                            "Image SD",
                        ],
                        _method_markdown_rows(
                            pd.read_csv(summary_path), "between_image_std"
                        ),
                    ),
                ]
            )
            if contrast_path.is_file():
                lines.extend(
                    [
                        "",
                        f"### {equalizer}: paired image-bootstrap contrasts",
                        "",
                        *_markdown_table(
                            [
                                "Contrast",
                                "Delta PSNR [95% CI]",
                                "p",
                                "Delta SSIM [95% CI]",
                                "p",
                            ],
                            _paired_markdown_rows(
                                pd.read_csv(contrast_path),
                                "mean_difference",
                                True,
                            ),
                        ),
                    ]
                )

    scs_root = root / "analysis" / "scs"
    summary_path = scs_root / "summary.csv"
    contrast_path = scs_root / "waveform_paired_contrasts.csv"
    if summary_path.is_file():
        summary = pd.read_csv(summary_path)
        lines.extend(
            [
                "",
                "## Subcarrier-spacing comparison (ZF)",
                "",
                "The bootstrap unit is the paired channel realization.",
            ]
        )
        for scs in sorted(summary["scs_khz"].unique()):
            part = summary[summary["scs_khz"] == scs]
            rows = _method_markdown_rows(part)
            counts = {
                str(row["waveform"]): int(row["observations_in_band"])
                for _, row in part[part["metric"] == "psnr"].iterrows()
            }
            for row in rows:
                internal = "raw" if row[0] == "OFDM" else row[0]
                row.append(counts[internal])
            lines.extend(
                [
                    "",
                    f"### {int(scs)} kHz summary",
                    "",
                    *_markdown_table(
                        ["Waveform", "PSNR [95% CI]", "SSIM [95% CI]", "N"],
                        rows,
                    ),
                ]
            )
        if contrast_path.is_file():
            contrasts = pd.read_csv(contrast_path)
            for scs in sorted(contrasts["scs_khz"].unique()):
                lines.extend(
                    [
                        "",
                        f"### {int(scs)} kHz paired contrasts",
                        "",
                        *_markdown_table(
                            [
                                "Contrast",
                                "Delta PSNR [95% CI]",
                                "p",
                                "Delta SSIM [95% CI]",
                                "p",
                            ],
                            _paired_markdown_rows(
                                contrasts[contrasts["scs_khz"] == scs],
                                "mean_difference",
                                True,
                            ),
                        ),
                    ]
                )

    output = root / "analysis" / "statistical_comparison.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def analyze_all(config: dict, repository_root: str | Path):
    for equalizer in ("ZF", "MMSE"):
        analyze_single(config, repository_root, equalizer)
        analyze_kodak(config, repository_root, equalizer)
    analyze_scs(config, repository_root)
    write_statistical_report(config, repository_root)
    root = resolve_run_root(config, repository_root)
    _save_hessian_q_vulnerability_figure(config, repository_root, root / "figures")
    _save_symbol_covariance_q_figure(config, repository_root, root / "figures")
    report = {
        "status": "completed",
        "inference": "ordinary 95% paired bootstrap intervals for pre-specified contrasts",
        "multiplicity_adjustment": "none",
        "channels": list(CHANNELS),
        "mixture_weights": {channel: 1 / len(CHANNELS) for channel in CHANNELS},
    }
    (root / "analysis" / "analysis_manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    study_manifest_path = root / "study_manifest.json"
    study_manifest = json.loads(study_manifest_path.read_text(encoding="utf-8"))
    study_manifest["status"] = "completed"
    study_manifest["analysis"] = report
    temporary = study_manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(study_manifest, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(study_manifest_path)
    if all(
        (root / "analysis" / "awgn" / f"{metric}_curve.csv").exists()
        for metric in ("psnr", "ssim")
    ):
        publish_paper_targets(config, repository_root)


def publish_paper_targets(config: dict, repository_root: str | Path):
    """Record generated-to-reference mappings without modifying reference targets.

    ``results/targets`` contains immutable copies of the original paper figures.
    The historical function name is retained for callers, but publication now
    means writing a manifest beside the study artifacts only.
    """
    import hashlib

    repository_root = Path(repository_root).resolve()
    root = resolve_run_root(config, repository_root)
    target = repository_root / "results" / "targets" / "jsac"
    model_snr = int(config["model_snr_db"])
    sources = {
        "curve_summary_cubic_square_zf.pdf": root / "figures" / f"ZF_PSNR_curve_{model_snr}dB.pdf",
        "curve_summary_cubic_square_mmse.pdf": root / "figures" / f"MMSE_PSNR_curve_{model_snr}dB.pdf",
        "trace_summary_square.pdf": root / "figures" / "Trace_10dB.pdf",
        "raw_cov_e_square.pdf": root / "figures" / "cov" / "UMa" / "MMSE_Raw_Cov_E_10dB.pdf",
        "raw_cov_rs_square.pdf": root / "figures" / "cov" / "UMa" / "MMSE_Raw_Cov_Rs_10dB.pdf",
        "raw_cov_n_square.pdf": root / "figures" / "cov" / "UMa" / "MMSE_Raw_Cov_N_10dB.pdf",
        "dup_cov_e_square.pdf": root / "figures" / "cov" / "UMa" / "MMSE_DUP_Cov_E_10dB.pdf",
        "dup_cov_rs_square.pdf": root / "figures" / "cov" / "UMa" / "MMSE_DUP_Cov_Rs_10dB.pdf",
        "dup_cov_n_square.pdf": root / "figures" / "cov" / "UMa" / "MMSE_DUP_Cov_N_10dB.pdf",
        "noise_distribution.pdf": root / "figures" / "Error_Distribution_10dB.pdf",
        "abs_loss_hessian_raw_square.pdf": (
            root / "figures" / "Hessian_Q_Vulnerability_10dB.pdf"
        ),
        "channel_profiles_normalized_square.pdf": (
            root / "figures" / "Symbol_Covariance_vs_Q_10dB.pdf"
        ),
    }
    missing = [str(path) for path in sources.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"refusing partial target publication; missing: {missing}")
    manifest = []
    for name, source in sources.items():
        destination = target / name
        manifest.append(
            {
                "reference_target": str(destination.relative_to(repository_root)),
                "source": str(source.relative_to(repository_root)),
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "reference_exists": destination.is_file(),
            }
        )
    (root / "analysis" / "published_targets.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    _register_catalog(repository_root, root, sources)


def _register_catalog(repository_root: Path, root: Path, sources: dict[str, Path]):
    """Atomically point the catalog at the completed replacement study."""
    from semantic_otfs.files import sha256

    catalog_path = repository_root / "results" / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    input_paths = [root / "study_manifest.json", root / "code_manifest.json"]
    input_paths.extend(sorted((root / "measurements").glob("**/metrics.csv")))
    input_paths.extend(sorted((root / "analysis").glob("**/*.csv")))
    input_paths.extend(sorted((root / "analysis" / "diagnostics").glob("**/*.npz")))
    inputs = []
    for path in dict.fromkeys(input_paths):
        if path.is_file():
            inputs.append(
                {
                    "path": path.relative_to(repository_root).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    study_id = "jsac.new-tr38901-mixture"
    study = {
        "id": study_id,
        "area": "jsac",
        "topic": "new-tr38901-mixture",
        "path": root.relative_to(repository_root).as_posix(),
        "kind": "jsac_new",
        "source": {"repository": "Semantic_OTFS_combined", "path": None},
        "plotter": "semantic_otfs.studies.jsac_analysis.replot_jsac_new",
        "reproduce": "python scripts/reproduce_paper.py",
        "inputs": inputs,
    }
    catalog["studies"] = [
        item for item in catalog["studies"] if item["id"] != study_id
    ] + [study]

    source_by_target = {
        f"results/targets/jsac/{name}": path for name, path in sources.items()
    }
    for target in catalog["paper_targets"]:
        source = source_by_target.get(target["path"])
        if source is None:
            continue
        target_path = repository_root / target["path"]
        target_digest = sha256(target_path)
        generated_digest = sha256(source)
        exact = generated_digest == target_digest
        target.update(
            {
                "source_study": study_id,
                "generated": source.relative_to(repository_root).as_posix(),
                "validation": {
                    "mode": "exact" if exact else "visual",
                    "status": "passed" if exact else "pending",
                    "note": None
                    if exact
                    else "Reference is immutable; verify the new TR 38.901 data figure visually.",
                },
                "sha256": target_digest,
                "size_bytes": target_path.stat().st_size,
                "generated_exists": True,
                "generated_sha256": generated_digest,
                "byte_exact": exact,
            }
        )
    temporary = catalog_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    temporary.replace(catalog_path)


def replot_jsac_new(run_dir: str | Path):
    """Recreate figures from finalized derived CSV/NPZ without rerunning trials."""
    run_dir = Path(run_dir).resolve()
    repository_root = run_dir.parents[3]
    config = json.loads((run_dir / "study_manifest.json").read_text(encoding="utf-8"))["config"]
    figure_dir = run_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    _save_hessian_q_vulnerability_figure(config, repository_root, figure_dir)
    _save_symbol_covariance_q_figure(config, repository_root, figure_dir)
    for equalizer in ("ZF", "MMSE"):
        frame = _wide(run_dir / "measurements" / "single" / equalizer / "metrics.csv")
        for response, ylabel in (("psnr", "PSNR (dB)"), ("ssim", "SSIM")):
            curves = pd.read_csv(
                run_dir / "analysis" / "single" / equalizer / f"{response}_curves.csv"
            )
            awgn_path = run_dir / "analysis" / "awgn" / f"{response}_curve.csv"
            if not awgn_path.exists():
                raise FileNotFoundError(f"AWGN curve is required for canonical figure: {awgn_path}")
            _save_single_curve_figure(
                frame,
                curves,
                pd.read_csv(awgn_path),
                config,
                equalizer,
                response,
                ylabel,
                figure_dir,
            )

    from semantic_otfs.statistics import gaussianity_test
    from semantic_otfs.studies.jsac_diagnostics import (
        COVARIANCE_CHANNELS,
        _conditional_covariances,
        _histogram,
        _save_matrix_csv,
        _save_plots,
    )

    complete_diagnostics = True
    for equalizer in ("ZF", "MMSE"):
        diagnostic = run_dir / "analysis" / "diagnostics" / equalizer
        if not (diagnostic / "trace_samples.csv").exists():
            complete_diagnostics = False
            continue
        trace_rows = pd.read_csv(diagnostic / "trace_samples.csv").to_dict("records")
        saved_errors = np.load(diagnostic / "latent_error_samples.npz")
        diagnostic_waveforms = tuple(
            waveform
            for waveform in WAVEFORMS
            if f"{waveform}_total_error" in saved_errors.files
        )
        histograms = {}
        histogram_rows = []
        gaussian_rows = []
        for waveform in diagnostic_waveforms:
            standardized, centers, density = _histogram(
                saved_errors[f"{waveform}_total_error"]
            )
            histograms[waveform] = {"center": centers, "density": density}
            histogram_rows.extend(
                {
                    "waveform": waveform,
                    "center": center,
                    "density": value,
                    "standardization": "per-realization mean/std",
                }
                for center, value in zip(centers, density, strict=True)
            )
            sample = standardized[:: max(1, standardized.size // 1_000_000)]
            gaussian_rows.append(
                {
                    "equalizer": equalizer,
                    "waveform": waveform,
                    "standardization": "per-realization mean/std",
                    **gaussianity_test(sample),
                }
            )
        pd.DataFrame(histogram_rows).to_csv(
            diagnostic / "error_histograms.csv", index=False
        )
        pd.DataFrame(gaussian_rows).to_csv(
            diagnostic / "gaussianity_tests.csv", index=False
        )
        artifacts = {}
        covariance_strength_rows = []
        trace_frame = pd.DataFrame(trace_rows)
        q_map = np.loadtxt(diagnostic / "q_diagonal_map.csv", delimiter=",")
        latent_side = int(q_map.shape[0])
        for waveform in diagnostic_waveforms:
            total = saved_errors[f"{waveform}_total_error"]
            residual = saved_errors[f"{waveform}_residual_error"]
            noise = saved_errors[f"{waveform}_noise_error"]
            latent_channels = int(total.shape[1] // (latent_side * latent_side))
            labels = trace_frame.loc[
                trace_frame["waveform"] == waveform, "channel"
            ].to_numpy()
            if len(labels) != len(total):
                raise RuntimeError(
                    f"saved diagnostic label mismatch for {equalizer}/{waveform}"
                )
            scoped, strength_rows = _conditional_covariances(
                total,
                residual,
                noise,
                (latent_side, latent_side, latent_channels),
                labels,
            )
            artifacts[waveform] = scoped
            covariance_strength_rows.extend(
                {"equalizer": equalizer, "waveform": waveform, **row}
                for row in strength_rows
            )
            for name, matrix in scoped.items():
                _save_matrix_csv(
                    diagnostic / "covariance" / f"{waveform}_{name}.csv", matrix
                )
        pd.DataFrame(covariance_strength_rows).to_csv(
            diagnostic / "covariance_strength_by_channel.csv", index=False
        )
        (diagnostic / "covariance_scope.json").write_text(
            json.dumps(
                {
                    "scope": "conditional",
                    "channels": list(COVARIANCE_CHANNELS),
                    "image": config["image"],
                    "trials": int(config.get("diagnostic_trials_per_channel", 16)),
                    "reason": "mechanism visualization without signed cancellation across heterogeneous environments",
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        _save_plots(
            run_dir,
            equalizer,
            trace_rows,
            artifacts,
            histograms,
            int(config["model_snr_db"]),
            diagnostic_waveforms,
        )

    covariance_source = (
        run_dir / "analysis" / "diagnostics" / "MMSE" / "covariance_error_samples.npz"
    )
    covariance_csv = (
        run_dir
        / "analysis"
        / "diagnostics"
        / "MMSE"
        / "covariance"
        / "raw_error_channel_cov.csv"
    )
    if covariance_source.exists() or covariance_csv.exists():
        from semantic_otfs.studies.jsac_diagnostics import replot_covariance_diagnostics

        replot_covariance_diagnostics(run_dir, "MMSE")

    if complete_diagnostics and int(config["model_snr_db"]) == 10:
        publish_paper_targets(config, repository_root)
    return {
        "figures": str((run_dir / "figures").resolve()),
        "published_targets": (
            str((run_dir / "analysis" / "published_targets.json").resolve())
            if complete_diagnostics and int(config["model_snr_db"]) == 10
            else None
        ),
    }
