"""Decoder-Hessian trace, error covariance, and Gaussianity diagnostics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from semantic_otfs.channels.simple import apply_mimo_taps
from semantic_otfs.equalization import apply_equalizer
from semantic_otfs.metrics import compute_esnr
from semantic_otfs.models import SemanticImageCodec
from semantic_otfs.receiver import Receiver
from semantic_otfs.statistics import gaussianity_test
from semantic_otfs.studies.jsac_new import (
    CHANNELS,
    WAVEFORMS,
    _input_snr,
    _receiver_config,
    _seed_triplet,
    build_channel,
    resolve_run_root,
)
from semantic_otfs.tasks import ImageReconstructionTask
from semantic_otfs.types import TrialContext
from semantic_otfs.waveforms import FramedMIMOWaveform


PLOT_COLORS = {
    "raw": "#202020",
    "D": "#7f7f7f",
    "P": "#d62728",
    "U": "#1f77b4",
    "UP": "#2ca02c",
    "DUP": "#9467bd",
    "DFT-S-OFDM": "#ff7f0e",
}
PLOT_LABELS = {"raw": "OFDM", "DFT-S-OFDM": "DFT-S"}
TRACE_MATCH_TOLERANCE_DB = 1.5
PAPER_SQUARE_SIDE_IN = 2.3
IEEE_DOUBLE_COLUMN_WIDTH_IN = 7.16
COVARIANCE_CHANNELS = ("UMi", "UMa", "TDL-D", "TDL-E")
PAPER_COVARIANCE_CHANNEL = "UMa"


def _selected_trial_ids(config, root, equalizer):
    path = root / "measurements" / "single" / equalizer / "metrics.csv"
    long = pd.read_csv(path)
    frame = long[long["metric_name"] == "esnr"].copy()
    parts = frame["condition_id"].str.split("/", n=1, expand=True)
    frame["channel"], frame["waveform"] = parts[0], parts[1]
    frame = frame[frame["waveform"] == "raw"]
    count = int(config.get("diagnostic_trials_per_channel", 16))
    target_esnr_db = float(config["model_snr_db"])
    selected = {}
    for channel in CHANNELS:
        part = frame[frame["channel"] == channel].copy()
        part["distance"] = np.abs(part["value"] - target_esnr_db)
        selected[channel] = part.nsmallest(count, "distance")["trial_id"].astype(int).tolist()
        if len(selected[channel]) != count:
            raise RuntimeError(f"not enough completed raw trials for {channel} diagnostics")
    return selected


def _grid(receiver, waveform, samples):
    synchronized = receiver.synchronize(
        np.asarray(samples).T,
        sync_reference=waveform.reference,
        dmrs=waveform.dmrs,
        dmrs_symbol=waveform.dmrs_symbol,
    )
    if isinstance(synchronized, tuple):
        return synchronized[0]
    from semantic_otfs.waveforms.framing import demodulate

    return demodulate(synchronized, waveform.layout)


def _recover_noisy_and_clean(waveform, receiver, frame, realization, context, channel):
    noise_rng = np.random.default_rng(context.noise_seed)
    noisy_samples = channel.propagate(frame, realization, context, noise_rng)
    propagate_clean = getattr(channel, "propagate_clean", None)
    clean_samples = (
        propagate_clean(frame, realization, context)
        if propagate_clean is not None
        else apply_mimo_taps(frame.samples, realization.taps)
    )
    noisy_grid = _grid(receiver, waveform, noisy_samples)
    clean_grid = _grid(receiver, waveform, clean_samples)
    noisy_grid = receiver.add_resource_grid_noise(
        noisy_grid, frame.resource_grid, context
    )
    estimate = receiver.estimate_channel(
        noisy_grid,
        dmrs=waveform.dmrs,
        dmrs_symbol=waveform.dmrs_symbol,
        channel_truth=realization,
    )
    equalized, metadata = receiver.detect(
        noisy_grid,
        estimate,
        dmrs=waveform.dmrs,
        dmrs_symbol=waveform.dmrs_symbol,
    )
    clean_equalized = apply_equalizer(
        clean_grid, metadata["matrices"], device=receiver.device
    )
    noisy = waveform.recover_equalized_grid(equalized, frame, context, metadata)
    clean = waveform.recover_equalized_grid(clean_equalized, frame, context)
    return noisy.symbols, clean.symbols


def _qforms(gt, directions, decoder, device, batch_size=8):
    import torch

    directions = np.asarray(directions, dtype=np.complex64)
    shape = tuple(gt.shape)
    output = []
    for start in range(0, len(directions), batch_size):
        direction = torch.as_tensor(directions[start : start + batch_size].reshape(-1, *shape), device=device)
        base = torch.as_tensor(
            np.repeat(gt[None, ...], len(direction), axis=0), device=device
        ).requires_grad_(True)
        with torch.enable_grad():
            _, jvp = torch.autograd.functional.jvp(
                lambda value: decoder(value),
                (base,),
                (direction,),
                create_graph=False,
                strict=False,
            )
            output.append(torch.mean(jvp.square(), dim=(1, 2, 3)).detach().cpu().numpy())
    return np.concatenate(output).astype(np.float32)


def _decoder_mse(gt, recovered, image_u8, decoder, device, batch_size=16):
    import torch

    target = torch.as_tensor(image_u8.astype(np.float32) / 255.0, device=device)
    shape = tuple(gt.shape)
    output = []
    for start in range(0, len(recovered), batch_size):
        values = torch.as_tensor(
            recovered[start : start + batch_size].reshape(-1, *shape), device=device
        )
        with torch.inference_mode():
            reconstruction = decoder(values).clamp_(0.0, 1.0)
            output.append(
                torch.mean((reconstruction - target[None, ...]) ** 2, dim=(1, 2, 3))
                .cpu()
                .numpy()
            )
    return np.concatenate(output).astype(np.float32)


def _q_diag(gt, decoder, device, probes=8):
    import torch

    torch.manual_seed(20260820)
    latent = torch.as_tensor(gt[None, ...], device=device)
    channels = latent.shape[-1]
    score = torch.zeros((*latent.shape[1:3], 2 * channels), device=device)
    for _ in range(int(probes)):
        realimag = torch.cat((latent.real, latent.imag), dim=-1).detach().requires_grad_(True)
        complex_value = torch.complex(realimag[..., :channels], realimag[..., channels:])
        reconstruction = decoder(complex_value)
        probe = torch.empty_like(reconstruction).bernoulli_(0.5).mul_(2).sub_(1)
        gradient = torch.autograd.grad((reconstruction * probe).sum(), realimag)[0]
        score += gradient.square().mean(dim=0)
    return (score / float(probes)).detach().cpu().numpy().astype(np.float32)


def _realimag(values, shape):
    grid = np.asarray(values, dtype=np.complex64).reshape(-1, *shape)
    return np.concatenate((grid.real, grid.imag), axis=-1).astype(np.float32)


def _standardize_each_realization(values):
    """Remove per-realization location/scale before pooling marginal shapes."""

    values = np.asarray(values, dtype=np.complex64)
    components = np.concatenate(
        (
            values.real.reshape(len(values), -1),
            values.imag.reshape(len(values), -1),
        ),
        axis=1,
    ).astype(np.float64)
    components -= np.mean(components, axis=1, keepdims=True)
    components /= np.maximum(np.std(components, axis=1, keepdims=True), 1e-12)
    return components.reshape(-1)


def _histogram(values, bins=241, limits=(-3.0, 3.0)):
    standardized = _standardize_each_realization(values)
    density, edges = np.histogram(
        standardized,
        bins=int(bins),
        range=tuple(map(float, limits)),
        density=True,
    )
    return standardized, (edges[:-1] + edges[1:]) / 2, density


def _matched_trace_summary(trace, target_esnr_db, waveforms=WAVEFORMS):
    """Average paired waveform points over common near-target diagnostic blocks."""

    trace = trace.copy()
    trace["in_band"] = trace["esnr_db"].between(
        float(target_esnr_db) - TRACE_MATCH_TOLERANCE_DB,
        float(target_esnr_db) + TRACE_MATCH_TOLERANCE_DB,
    )
    complete = trace.groupby(["channel", "trial_id"], observed=True)["in_band"].agg(
        ["all", "size"]
    )
    keys = complete[(complete["all"]) & (complete["size"] == len(waveforms))].index
    if len(keys) < 2:
        raise RuntimeError("not enough common ESNR-matched blocks for trace summary")
    matched = trace.set_index(["channel", "trial_id"]).loc[keys].reset_index()
    summary = (
        matched.groupby("waveform", observed=True)[["trace_q_error", "decoder_mse"]]
        .agg(["mean", "std", "count"])
        .reindex(waveforms)
    )
    return matched, summary


def _second_moment(samples):
    samples = np.asarray(samples, dtype=np.float32)
    return (samples.T @ samples / float(len(samples))).astype(np.float32)


def _covariances(total, residual, noise, shape):
    components = {"error": total, "residual": residual, "noise": noise}
    output = {}
    for name, values in components.items():
        realimag = _realimag(values, shape)
        channel_samples = realimag.reshape(-1, realimag.shape[-1])
        spatial_samples = np.transpose(realimag, (0, 3, 1, 2)).reshape(
            -1, shape[0] * shape[1]
        )
        output[f"{name}_channel_cov"] = _second_moment(channel_samples)
        output[f"{name}_spatial_cov"] = _second_moment(spatial_samples)
        output[f"{name}_power_map"] = np.mean(realimag**2, axis=(0, 3))
    return output


def _covariance_strength(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    diagonal_mean = float(np.mean(np.diag(matrix)))
    off_diagonal = matrix[~np.eye(matrix.shape[0], dtype=bool)]
    off_diagonal_rms = float(np.sqrt(np.mean(off_diagonal**2)))
    return {
        "diagonal_mean": diagonal_mean,
        "off_diagonal_rms": off_diagonal_rms,
        "off_diagonal_rms_over_diagonal": (
            off_diagonal_rms / max(abs(diagonal_mean), 1e-20)
        ),
    }


def _conditional_covariances(
    total, residual, noise, shape, channel_labels, selected_channel=PAPER_COVARIANCE_CHANNEL
):
    """Return a conditional covariance panel plus all-environment diagnostics."""

    channel_labels = np.asarray(channel_labels, dtype=str)
    components = {"error": total, "residual": residual, "noise": noise}
    selected = np.flatnonzero(channel_labels == selected_channel)
    if selected.size < 2:
        raise RuntimeError(
            f"not enough {selected_channel} trials for conditional covariance"
        )
    artifacts = _covariances(
        np.asarray(total)[selected],
        np.asarray(residual)[selected],
        np.asarray(noise)[selected],
        shape,
    )
    rows = []
    for channel in CHANNELS:
        indices = np.flatnonzero(channel_labels == channel)
        if indices.size < 2:
            continue
        scoped = _covariances(
            np.asarray(total)[indices],
            np.asarray(residual)[indices],
            np.asarray(noise)[indices],
            shape,
        )
        for component in components:
            rows.append(
                {
                    "channel": channel,
                    "component": component,
                    "trials": int(indices.size),
                    **_covariance_strength(scoped[f"{component}_channel_cov"]),
                }
            )
    return artifacts, rows


def _save_matrix_csv(path, matrix):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.asarray(matrix), delimiter=",")


def _save_covariance_plots(
    root, equalizer, artifacts, model_snr_db, channel=PAPER_COVARIANCE_CHANNEL
):
    """Save every waveform covariance panel under the canonical subdirectory."""

    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    if str(equalizer).upper() != "MMSE":
        return []
    model_snr_db = int(model_snr_db)
    figure_dir = Path(root) / "figures"
    covariance_root = figure_dir / "cov"
    covariance_root.mkdir(parents=True, exist_ok=True)
    for legacy_flat in covariance_root.glob("*.pdf"):
        legacy_flat.unlink()
    covariance_dir = covariance_root / str(channel)
    covariance_dir.mkdir(parents=True, exist_ok=True)
    shared_norms = {}
    for component in ("error", "residual", "noise"):
        vmax = max(
            float(
                np.max(
                    np.abs(artifacts[waveform][f"{component}_channel_cov"])
                )
            )
            for waveform in WAVEFORMS
        )
        vmax = max(vmax, 1e-12)
        shared_norms[component] = (
            vmax,
            mcolors.SymLogNorm(
                linthresh=max(vmax * 0.05, 1e-8),
                linscale=1.0,
                vmin=-vmax,
                vmax=vmax,
                base=10.0,
            ),
        )
    outputs = []
    for waveform in WAVEFORMS:
        values = artifacts[waveform]
        display_name = "Raw" if waveform == "raw" else waveform
        for component, suffix, title in (
            ("error", "E", r"Second moment of $e$"),
            ("residual", "Rs", r"Second moment of $Rs$"),
            ("noise", "N", r"Second moment of $n$"),
        ):
            matrix = values[f"{component}_channel_cov"]
            vmax, norm = shared_norms[component]
            fig, ax = plt.subplots(
                figsize=(PAPER_SQUARE_SIDE_IN, PAPER_SQUARE_SIDE_IN), dpi=300
            )
            image = ax.imshow(
                matrix,
                cmap="coolwarm",
                norm=norm,
                aspect="equal",
                interpolation="nearest",
            )
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
            colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
            major = 10.0 ** np.floor(np.log10(vmax))
            colorbar.set_ticks([-major, -major / 10.0, 0.0, major / 10.0, major])
            fig.tight_layout()
            output = (
                covariance_dir
                / f"MMSE_{display_name}_Cov_{suffix}_{model_snr_db}dB.pdf"
            )
            fig.savefig(output, format="pdf", bbox_inches="tight")
            plt.close(fig)
            outputs.append(output)

    # These were generated before covariance figures received their own folder.
    for waveform in ("Raw", "DUP"):
        for suffix in ("E", "Rs", "N"):
            legacy = figure_dir / f"{waveform}_Cov_{suffix}_{model_snr_db}dB.pdf"
            if legacy.is_file():
                legacy.unlink()
    return outputs


def _save_covariance_comparison(
    root,
    artifacts,
    model_snr_db,
    channel=PAPER_COVARIANCE_CHANNEL,
):
    """Save a double-column OFDM/DUP covariance comparison with one scale."""

    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    model_snr_db = int(model_snr_db)
    waveforms = ("raw", "DUP")
    components = (
        ("error", r"Error second moment"),
        ("residual", r"Residual second moment"),
        ("noise", r"Noise second moment"),
    )
    matrices = {
        (component, waveform): np.asarray(
            artifacts[waveform][f"{component}_channel_cov"]
        )
        for component, _ in components
        for waveform in waveforms
    }
    vmax = max(float(np.max(np.abs(matrix))) for matrix in matrices.values())
    vmax = max(vmax, 1e-12)
    norm = mcolors.SymLogNorm(
        linthresh=max(vmax * 0.05, 1e-8),
        linscale=1.0,
        vmin=-vmax,
        vmax=vmax,
        base=10.0,
    )

    fig = plt.figure(figsize=(IEEE_DOUBLE_COLUMN_WIDTH_IN, 1.40), dpi=300)
    grid = fig.add_gridspec(
        1,
        7,
        width_ratios=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.075),
        left=0.012,
        right=0.955,
        bottom=0.17,
        top=0.81,
        wspace=0.10,
    )
    groups = []
    image = None
    for group_index, (component, group_label) in enumerate(components):
        axes = []
        for waveform_index, waveform in enumerate(waveforms):
            ax = fig.add_subplot(grid[0, 2 * group_index + waveform_index])
            image = ax.imshow(
                matrices[(component, waveform)],
                cmap="coolwarm",
                norm=norm,
                aspect="equal",
                interpolation="nearest",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
            axes.append(ax)
        groups.append((axes, group_label))

    color_axis = fig.add_subplot(grid[0, 6])
    colorbar = fig.colorbar(image, cax=color_axis)
    major = 10.0 ** np.floor(np.log10(vmax))
    colorbar.set_ticks([-major, -major / 10.0, 0.0, major / 10.0, major])
    colorbar.ax.tick_params(labelsize=5.5, width=0.5, length=2.0, pad=1.2)
    colorbar.outline.set_linewidth(0.5)

    fig.canvas.draw()
    for axes, group_label in groups:
        left = axes[0].get_position().x0
        right = axes[1].get_position().x1
        line = Line2D(
            [left, right],
            [0.85, 0.85],
            transform=fig.transFigure,
            linewidth=0.7,
            color="black",
            solid_capstyle="butt",
            clip_on=False,
        )
        fig.add_artist(line)
        fig.text(
            (left + right) / 2.0,
            0.91,
            group_label,
            ha="center",
            va="center",
            fontsize=8,
        )
        for ax, waveform in zip(axes, waveforms):
            position = ax.get_position()
            fig.text(
                (position.x0 + position.x1) / 2.0,
                0.09,
                "OFDM" if waveform == "raw" else "DUP",
                ha="center",
                va="center",
                fontsize=8,
            )

    output = Path(root) / "figures" / f"{channel}_Covariance_{model_snr_db}dB.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf")
    plt.close(fig)
    return output


def _save_trace_panel(figure_dir, model_snr_db, waveforms, trace_x, trace_y, coefficients, r_squared):
    """Render the retained trace points without altering their numerical values."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    fig, ax = plt.subplots(
        figsize=(PAPER_SQUARE_SIDE_IN, PAPER_SQUARE_SIDE_IN), dpi=300
    )
    # Scientific mantissas are short enough to restore the target-like
    # centered square panel. Leave a little space above/right for the two
    # shared x10^-3 multipliers without shifting the axes box.
    fig.subplots_adjust(left=0.30, right=0.94, bottom=0.25, top=0.86)
    ax.set_box_aspect(1)
    label_offsets = {
        "raw": (8, 9, "left"), "D": (-12, 10, "right"),
        "P": (-2, 10, "center"), "U": (-10, -10, "right"),
        "UP": (10, 10, "left"), "DUP": (10, -10, "left"),
        "DFT-S-OFDM": (10, -10, "left"),
    }
    waveform_points = {
        waveform: (float(x_value), float(y_value))
        for waveform, x_value, y_value in zip(
            waveforms, trace_x, trace_y, strict=True
        )
    }
    x_span = max(float(np.ptp(trace_x)), 1e-12)
    y_span = max(float(np.ptp(trace_y)), 1e-12)
    raw_x, raw_y = waveform_points["raw"]
    d_x, d_y = waveform_points["D"]
    if abs(raw_x - d_x) < 0.12 * x_span and abs(raw_y - d_y) < 0.12 * y_span:
        # The 10-dB diagnostic puts OFDM and D almost on top of each
        # other. Separate only this close pair; preserve the registered
        # offsets for the other operating points.
        label_offsets["raw"] = (-10, -7, "right")
        label_offsets["D"] = (-13, 11, "right")
    if "DFT-S-OFDM" in waveform_points:
        dfts_x, dfts_y = waveform_points["DFT-S-OFDM"]
        if dfts_x > float(np.min(trace_x)) + 0.88 * x_span:
            label_offsets["DFT-S-OFDM"] = (-10, -10, "right")
        dup_x, dup_y = waveform_points["DUP"]
        if (
            abs(dfts_x - dup_x) < 0.12 * x_span
            and abs(dfts_y - dup_y) < 0.12 * y_span
        ):
            label_offsets["DFT-S-OFDM"] = (12, -13, "left")
            label_offsets["DUP"] = (-10, -5, "right")
    for waveform, x_value, y_value in zip(waveforms, trace_x, trace_y, strict=True):
        ax.scatter(
            x_value, y_value, s=34, color=PLOT_COLORS[waveform],
            edgecolor="white", linewidth=0.4, zorder=3,
        )
        dx, dy, horizontal_alignment = label_offsets[waveform]
        if waveform == "raw" and x_value > float(np.median(trace_x)):
            dx, horizontal_alignment = -8, "right"
        ax.annotate(
            PLOT_LABELS.get(waveform, waveform),
            (x_value, y_value), xytext=(dx, dy),
            textcoords="offset points", fontsize=5.8,
            ha=horizontal_alignment, va="center",
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.7},
            arrowprops={"arrowstyle": "-", "lw": 0.45, "color": "0.55"},
        )
    x_padding = max(0.15 * float(np.ptp(trace_x)), 1e-12)
    y_padding = max(0.24 * float(np.ptp(trace_y)), 1e-12)
    ax.set_xlim(float(np.min(trace_x) - x_padding), float(np.max(trace_x) + x_padding))
    ax.set_ylim(float(np.min(trace_y) - y_padding), float(np.max(trace_y) + y_padding))
    x_line = np.asarray(ax.get_xlim())
    ax.plot(x_line, np.polyval(coefficients, x_line), "--", color="0.45", lw=1.1)
    ax.set_xlabel(r"$\frac{1}{2}\mathrm{Tr}(Q\Sigma_e)$")
    ax.set_ylabel("Reconstruction MSE", labelpad=2)
    ax.text(0.04, 0.96, rf"$R^2={r_squared:.3f}$", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    ax.grid(True, alpha=0.25)
    ax.tick_params(axis="both", labelsize=7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    # Both quantities are naturally O(1e-3). Keep readable mantissas on
    # the ticks (for example 1.35) and show one shared x10^-3 multiplier
    # per axis instead of long 0.00135-style decimals.
    for axis in (ax.xaxis, ax.yaxis):
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-3, -3))
        formatter.set_useOffset(False)
        axis.set_major_formatter(formatter)
        axis.get_offset_text().set_fontsize(7)
    ax.tick_params(axis="x", labelrotation=25)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    fig.savefig(figure_dir / f"Trace_{model_snr_db}dB.pdf")
    plt.close(fig)


def replot_trace_summary(run_dir, equalizer="ZF", model_snr_db=10):
    """Replot a retained trace summary; no simulations or refitting are performed."""
    root = Path(run_dir)
    data = pd.read_csv(root / "analysis" / "diagnostics" / equalizer / "trace_summary.csv")
    assert (data["equalizer"] == equalizer).all()
    assert (data["target_esnr_db"] == model_snr_db).all()
    coefficients = data.iloc[0][["linear_slope", "linear_intercept"]].to_numpy(dtype=float)
    _save_trace_panel(root / "figures", model_snr_db, tuple(data["waveform"]),
                      data["trace_q_error_mean"].to_numpy(), data["decoder_mse_mean"].to_numpy(),
                      coefficients, float(data.iloc[0]["linear_r_squared"]))
    return root / "figures" / f"Trace_{model_snr_db}dB.pdf"


def _save_plots(
    root,
    equalizer,
    trace_rows,
    artifacts,
    histograms,
    model_snr_db=10,
    waveforms=WAVEFORMS,
):
    import matplotlib.pyplot as plt

    figure_dir = root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    trace = pd.DataFrame(trace_rows)
    model_snr_db = int(model_snr_db)
    waveforms = tuple(waveforms)
    matched, summary = _matched_trace_summary(trace, model_snr_db, waveforms)
    matched_blocks = matched.drop_duplicates(["channel", "trial_id"])
    channel_counts = {
        str(channel): int(count)
        for channel, count in matched_blocks.groupby("channel", observed=True).size().items()
    }
    trace_x = np.asarray(
        [summary.loc[waveform, ("trace_q_error", "mean")] for waveform in waveforms]
    )
    trace_y = np.asarray(
        [summary.loc[waveform, ("decoder_mse", "mean")] for waveform in waveforms]
    )
    coefficients = np.polyfit(trace_x, trace_y, deg=1)
    predicted = np.polyval(coefficients, trace_x)
    denominator = np.sum((trace_y - np.mean(trace_y)) ** 2)
    r_squared = 1.0 - np.sum((trace_y - predicted) ** 2) / max(denominator, 1e-20)
    trace_summary_rows = []
    for waveform, x_value, y_value in zip(waveforms, trace_x, trace_y, strict=True):
        trace_summary_rows.append(
            {
                "equalizer": equalizer,
                "waveform": waveform,
                "target_esnr_db": float(model_snr_db),
                "tolerance_db": TRACE_MATCH_TOLERANCE_DB,
                "paired_blocks": int(summary.loc[waveform, ("trace_q_error", "count")]),
                "matched_channels": int(len(channel_counts)),
                "channel_block_counts": json.dumps(channel_counts, sort_keys=True),
                "trace_q_error_mean": float(x_value),
                "trace_q_error_std": float(summary.loc[waveform, ("trace_q_error", "std")]),
                "decoder_mse_mean": float(y_value),
                "decoder_mse_std": float(summary.loc[waveform, ("decoder_mse", "std")]),
                "linear_slope": float(coefficients[0]),
                "linear_intercept": float(coefficients[1]),
                "linear_r_squared": float(r_squared),
            }
        )
    pd.DataFrame(trace_summary_rows).to_csv(
        root / "analysis" / "diagnostics" / equalizer / "trace_summary.csv",
        index=False,
    )
    if equalizer == "ZF":
        _save_trace_panel(figure_dir, model_snr_db, waveforms, trace_x, trace_y, coefficients, r_squared)

        fig, ax = plt.subplots(figsize=(3.45, 2.7), dpi=300)
        for waveform, color in (
            ("raw", PLOT_COLORS["raw"]),
            ("DFT-S-OFDM", PLOT_COLORS["DFT-S-OFDM"]),
            ("DUP", PLOT_COLORS["DUP"]),
        ):
            if waveform not in histograms:
                continue
            values = histograms[waveform]
            ax.plot(
                values["center"],
                values["density"],
                color=color,
                lw=1.5,
                label=PLOT_LABELS.get(waveform, waveform),
            )
        center = histograms["raw"]["center"]
        ax.plot(center, np.exp(-0.5 * center**2) / np.sqrt(2 * np.pi),
                "--", color="black", lw=1.3, label="Normal")
        ax.set_xlim(-3, 3)
        ax.set_title("Empirical Error Distribution")
        ax.set_xlabel("Per-realization standardized error")
        ax.set_ylabel("Density")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(figure_dir / f"Error_Distribution_{model_snr_db}dB.pdf")
        plt.close(fig)



def run_covariance_diagnostics(
    config: dict, repository_root: str | Path, equalizer: str = "MMSE"
):
    """Generate conditional covariance artifacts without the costly Hessian/JVP pass."""

    equalizer = str(equalizer).upper()
    if equalizer != "MMSE":
        raise ValueError("the paper covariance decomposition is defined for MMSE")
    repository_root = Path(repository_root).resolve()
    root = resolve_run_root(config, repository_root)
    output = root / "analysis" / "diagnostics" / equalizer
    output.mkdir(parents=True, exist_ok=True)
    selected_by_channel = _selected_trial_ids(config, root, equalizer)
    task = ImageReconstructionTask(repository_root)
    sample = task.load_sample(config["image"])
    model = SemanticImageCodec(int(config["model_snr_db"]), repository_root / "logs")
    model.load(config["device"])
    try:
        encoded = model.encode(sample.model_input)
        latent_shape = tuple(encoded.metadata["latent_shape"])
        gt_flat = np.asarray(encoded.symbols, dtype=np.complex64)
        saved_sample_path = output / "covariance_error_samples.npz"
        if saved_sample_path.is_file():
            with np.load(saved_sample_path) as previous:
                samples = {key: previous[key] for key in previous.files}
        else:
            samples = {}
        sample_csv = output / "covariance_samples.csv"
        strength_csv = output / "covariance_strength_by_channel.csv"
        sample_rows = (
            pd.read_csv(sample_csv).to_dict("records") if sample_csv.is_file() else []
        )
        strength_rows = (
            pd.read_csv(strength_csv).to_dict("records")
            if strength_csv.is_file()
            else []
        )
        outputs = []
        for channel_name in COVARIANCE_CHANNELS:
            selected = selected_by_channel[channel_name]
            required = [
                f"{channel_name}_{waveform}_{component}_error"
                for waveform in WAVEFORMS
                for component in ("total", "residual", "noise")
            ]
            if all(key in samples for key in required):
                artifacts_by_waveform = {
                    waveform: _covariances(
                        samples[f"{channel_name}_{waveform}_total_error"],
                        samples[f"{channel_name}_{waveform}_residual_error"],
                        samples[f"{channel_name}_{waveform}_noise_error"],
                        latent_shape,
                    )
                    for waveform in WAVEFORMS
                }
                outputs.extend(
                    _save_covariance_plots(
                        root,
                        equalizer,
                        artifacts_by_waveform,
                        int(config["model_snr_db"]),
                        channel_name,
                    )
                )
                continue
            channel_index = CHANNELS.index(channel_name)
            channel = build_channel(
                channel_name,
                config["device"],
                config.get("channel_generation_device"),
                int(config.get("channel_generation_batch_size", 512)),
                config.get("legacy_phy"),
                float(config.get("tdl_delay_spread_ns", 100.0)),
            )
            artifacts_by_waveform = {}
            for waveform_name in WAVEFORMS:
                waveform = FramedMIMOWaveform(
                    waveform_name, int(config["model_snr_db"]), 15
                )
                receiver = Receiver(
                    config=_receiver_config(config),
                    layout=waveform.layout,
                    equalizer=equalizer,
                    device=config["device"],
                )
                recovered_values, clean_values = [], []
                for trial_id in selected:
                    seeds = _seed_triplet(config["seed"], channel_index, trial_id)
                    context = TrialContext(
                        trial_id=trial_id,
                        sample_id=config["image"],
                        condition_id=f"{channel_name}/{waveform_name}",
                        base_seed=int(config["seed"]),
                        channel_seed=int(seeds[1]),
                        noise_seed=int(seeds[2]),
                        transform_seed=int(config["seed"]),
                        metadata={
                            "snr_db": _input_snr(
                                config, equalizer, channel_index, trial_id
                            ),
                            "channel": channel_name,
                        },
                    )
                    frame = waveform.transmit(encoded, context)
                    realization = channel.realize(
                        frame, context, np.random.default_rng(context.channel_seed)
                    )
                    noisy, clean = _recover_noisy_and_clean(
                        waveform, receiver, frame, realization, context, channel
                    )
                    recovered_values.append(noisy)
                    clean_values.append(clean)
                    sample_rows.append(
                        {
                            "equalizer": equalizer,
                            "waveform": waveform_name,
                            "channel": channel_name,
                            "trial_id": int(trial_id),
                            "input_snr_db": float(context.metadata["snr_db"]),
                            "esnr_db": compute_esnr(gt_flat, noisy),
                        }
                    )
                recovered_values = np.asarray(recovered_values, dtype=np.complex64)
                clean_values = np.asarray(clean_values, dtype=np.complex64)
                total = recovered_values - gt_flat[None, :]
                residual = clean_values - gt_flat[None, :]
                noise = recovered_values - clean_values
                artifacts = _covariances(total, residual, noise, latent_shape)
                artifacts_by_waveform[waveform_name] = artifacts
                for name, matrix in artifacts.items():
                    _save_matrix_csv(
                        output
                        / "covariance"
                        / channel_name
                        / f"{waveform_name}_{name}.csv",
                        matrix,
                    )
                for component in ("error", "residual", "noise"):
                    strength_rows.append(
                        {
                            "equalizer": equalizer,
                            "waveform": waveform_name,
                            "channel": channel_name,
                            "component": component,
                            "trials": len(selected),
                            **_covariance_strength(
                                artifacts[f"{component}_channel_cov"]
                            ),
                        }
                    )
                prefix = f"{channel_name}_{waveform_name}"
                samples[f"{prefix}_total_error"] = total
                samples[f"{prefix}_residual_error"] = residual
                samples[f"{prefix}_noise_error"] = noise
            outputs.extend(
                _save_covariance_plots(
                    root,
                    equalizer,
                    artifacts_by_waveform,
                    int(config["model_snr_db"]),
                    channel_name,
                )
            )
        samples["latent_shape"] = np.asarray(latent_shape, dtype=np.int32)
        np.savez_compressed(output / "covariance_error_samples.npz", **samples)
        pd.DataFrame(sample_rows).to_csv(
            output / "covariance_samples.csv", index=False
        )
        pd.DataFrame(strength_rows).to_csv(
            output / "covariance_strength_by_channel.csv", index=False
        )
        (output / "covariance_scope.json").write_text(
            json.dumps(
                {
                    "scope": "conditional",
                    "channels": list(COVARIANCE_CHANNELS),
                    "equalizer": equalizer,
                    "model_snr_db": int(config["model_snr_db"]),
                    "image": config["image"],
                    "trials_per_channel": int(
                        config.get("diagnostic_trials_per_channel", 16)
                    ),
                    "shared_color_scale_across_waveforms": True,
                    "reason": "mechanism visualization without signed cancellation across heterogeneous environments",
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return outputs
    finally:
        model.close()


def replot_covariance_diagnostics(run_dir: str | Path, equalizer: str = "MMSE"):
    """Recreate all covariance PDFs from retained error samples or CSV matrices."""

    run_dir = Path(run_dir).resolve()
    equalizer = str(equalizer).upper()
    manifest = json.loads((run_dir / "study_manifest.json").read_text(encoding="utf-8"))
    model_snr_db = int(manifest["config"]["model_snr_db"])
    diagnostic = run_dir / "analysis" / "diagnostics" / equalizer
    covariance_samples = diagnostic / "covariance_error_samples.npz"
    full_samples = diagnostic / "latent_error_samples.npz"
    artifacts_by_channel = {}
    if covariance_samples.is_file():
        saved = np.load(covariance_samples)
        latent_shape = tuple(int(value) for value in saved["latent_shape"])
        for channel in COVARIANCE_CHANNELS:
            artifacts_by_channel[channel] = {
                waveform: _covariances(
                    saved[f"{channel}_{waveform}_total_error"],
                    saved[f"{channel}_{waveform}_residual_error"],
                    saved[f"{channel}_{waveform}_noise_error"],
                    latent_shape,
                )
                for waveform in WAVEFORMS
            }
    elif full_samples.is_file():
        saved = np.load(full_samples)
        trace = pd.read_csv(diagnostic / "trace_samples.csv")
        side = int(np.loadtxt(diagnostic / "q_diagonal_map.csv", delimiter=",").shape[0])
        channels = int(saved["raw_total_error"].shape[1] // (side * side))
        latent_shape = (side, side, channels)
        for channel in COVARIANCE_CHANNELS:
            artifacts_by_channel[channel] = {}
            for waveform in WAVEFORMS:
                labels = trace.loc[trace["waveform"] == waveform, "channel"].to_numpy()
                indices = np.flatnonzero(labels == channel)
                artifacts_by_channel[channel][waveform] = _covariances(
                    saved[f"{waveform}_total_error"][indices],
                    saved[f"{waveform}_residual_error"][indices],
                    saved[f"{waveform}_noise_error"][indices],
                    latent_shape,
                )
    else:
        for channel in COVARIANCE_CHANNELS:
            artifacts_by_channel[channel] = {
                waveform: {
                    f"{component}_channel_cov": np.loadtxt(
                        diagnostic
                        / "covariance"
                        / channel
                        / f"{waveform}_{component}_channel_cov.csv",
                        delimiter=",",
                    )
                    for component in ("error", "residual", "noise")
                }
                for waveform in WAVEFORMS
            }

    outputs = []
    for channel, artifacts in artifacts_by_channel.items():
        for waveform, values in artifacts.items():
            for name, matrix in values.items():
                _save_matrix_csv(
                    diagnostic / "covariance" / channel / f"{waveform}_{name}.csv",
                    matrix,
                )
        outputs.extend(
            _save_covariance_plots(
                run_dir, equalizer, artifacts, model_snr_db, channel
            )
        )
    (diagnostic / "covariance_scope.json").write_text(
        json.dumps(
            {
                "scope": "conditional",
                "channels": list(COVARIANCE_CHANNELS),
                "paper_channel": PAPER_COVARIANCE_CHANNEL,
                "equalizer": equalizer,
                "model_snr_db": model_snr_db,
                "image": manifest["config"]["image"],
                "trials_per_channel": int(
                    manifest["config"].get("diagnostic_trials_per_channel", 16)
                ),
                "shared_color_scale_across_waveforms": True,
                "reason": "mechanism visualization without signed cancellation across heterogeneous environments",
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return outputs


def run_diagnostics(config: dict, repository_root: str | Path, equalizer: str):
    repository_root = Path(repository_root).resolve()
    root = resolve_run_root(config, repository_root)
    selected = _selected_trial_ids(config, root, equalizer)
    output = root / "analysis" / "diagnostics" / equalizer
    output.mkdir(parents=True, exist_ok=True)
    task = ImageReconstructionTask(repository_root)
    sample = task.load_sample(config["image"])
    model = SemanticImageCodec(int(config["model_snr_db"]), repository_root / "logs")
    model.load(config["device"])
    try:
        encoded = model.encode(sample.model_input)
        latent_shape = tuple(encoded.metadata["latent_shape"])
        gt = np.asarray(encoded.symbols).reshape(latent_shape)
        q_diag = _q_diag(gt, model.decoder, model.device)
        _save_matrix_csv(output / "q_diagonal_map.csv", np.mean(q_diag, axis=-1))
        _save_matrix_csv(
            output / "q_channel_profile.csv", np.mean(q_diag, axis=(0, 1))
        )
        trace_rows = []
        artifact_by_waveform = {}
        covariance_strength_rows = []
        histogram_by_waveform = {}
        gaussian_rows = []
        raw_arrays = {}
        channel_objects = {
            name: build_channel(
                name,
                config["device"],
                config.get("channel_generation_device"),
                int(config.get("channel_generation_batch_size", 512)),
                config.get("legacy_phy"),
                float(config.get("tdl_delay_spread_ns", 100.0)),
            )
            for name in CHANNELS
        }
        for waveform_name in WAVEFORMS:
            recovered_values, clean_values, labels = [], [], []
            for channel_index, channel_name in enumerate(CHANNELS):
                channel = channel_objects[channel_name]
                waveform = FramedMIMOWaveform(waveform_name, int(config["model_snr_db"]), 15)
                receiver = Receiver(
                    config=_receiver_config(config),
                    layout=waveform.layout,
                    equalizer=equalizer,
                    device=config["device"],
                )
                for trial_id in selected[channel_name]:
                    seeds = _seed_triplet(config["seed"], channel_index, trial_id)
                    context = TrialContext(
                        trial_id=trial_id,
                        sample_id=config["image"],
                        condition_id=f"{channel_name}/{waveform_name}",
                        base_seed=int(config["seed"]),
                        channel_seed=int(seeds[1]),
                        noise_seed=int(seeds[2]),
                        transform_seed=int(config["seed"]),
                        metadata={
                            "snr_db": _input_snr(config, equalizer, channel_index, trial_id),
                            "channel": channel_name,
                        },
                    )
                    frame = waveform.transmit(encoded, context)
                    realization = channel.realize(
                        frame, context, np.random.default_rng(context.channel_seed)
                    )
                    noisy, clean = _recover_noisy_and_clean(
                        waveform, receiver, frame, realization, context, channel
                    )
                    recovered_values.append(noisy)
                    clean_values.append(clean)
                    labels.append((channel_name, trial_id))
            recovered_values = np.asarray(recovered_values, dtype=np.complex64)
            clean_values = np.asarray(clean_values, dtype=np.complex64)
            gt_flat = np.asarray(encoded.symbols, dtype=np.complex64)
            total = recovered_values - gt_flat[None, :]
            residual = clean_values - gt_flat[None, :]
            noise = recovered_values - clean_values
            q_total = _qforms(gt, total, model.decoder, model.device)
            q_residual = _qforms(gt, residual, model.decoder, model.device)
            q_noise = _qforms(gt, noise, model.decoder, model.device)
            mse = _decoder_mse(gt, recovered_values, sample.target, model.decoder, model.device)
            for index, (channel_name, trial_id) in enumerate(labels):
                trace_rows.append(
                    {
                        "equalizer": equalizer,
                        "waveform": waveform_name,
                        "channel": channel_name,
                        "trial_id": trial_id,
                        "esnr_db": compute_esnr(gt_flat, recovered_values[index]),
                        "trace_q_error": q_total[index],
                        "trace_q_residual": q_residual[index],
                        "trace_q_noise": q_noise[index],
                        "decoder_mse": mse[index],
                    }
                )
            artifacts, strength_rows = _conditional_covariances(
                total,
                residual,
                noise,
                latent_shape,
                [channel_name for channel_name, _ in labels],
            )
            artifact_by_waveform[waveform_name] = artifacts
            covariance_strength_rows.extend(
                {"equalizer": equalizer, "waveform": waveform_name, **row}
                for row in strength_rows
            )
            for name, matrix in artifacts.items():
                _save_matrix_csv(output / "covariance" / f"{waveform_name}_{name}.csv", matrix)
            standardized, centers, density = _histogram(total)
            histogram_by_waveform[waveform_name] = {"center": centers, "density": density}
            sample_for_test = standardized[:: max(1, standardized.size // 1_000_000)]
            normality = gaussianity_test(sample_for_test)
            gaussian_rows.append(
                {
                    "equalizer": equalizer,
                    "waveform": waveform_name,
                    "standardization": "per-realization mean/std",
                    **normality,
                }
            )
            raw_arrays[f"{waveform_name}_total_error"] = total
            raw_arrays[f"{waveform_name}_residual_error"] = residual
            raw_arrays[f"{waveform_name}_noise_error"] = noise

        pd.DataFrame(trace_rows).to_csv(output / "trace_samples.csv", index=False)
        pd.DataFrame(gaussian_rows).to_csv(output / "gaussianity_tests.csv", index=False)
        pd.DataFrame(covariance_strength_rows).to_csv(
            output / "covariance_strength_by_channel.csv", index=False
        )
        (output / "covariance_scope.json").write_text(
            json.dumps(
                {
                    "scope": "conditional",
                    "channels": list(COVARIANCE_CHANNELS),
                    "image": config["image"],
                    "trials": int(config.get("diagnostic_trials_per_channel", 16)),
                    "shared_color_scale_across_waveforms": True,
                    "reason": "mechanism visualization without signed cancellation across heterogeneous environments",
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        histogram_rows = [
            {"waveform": waveform, "center": center, "density": density}
            for waveform, values in histogram_by_waveform.items()
            for center, density in zip(values["center"], values["density"], strict=True)
        ]
        pd.DataFrame(histogram_rows).to_csv(output / "error_histograms.csv", index=False)
        np.savez_compressed(output / "latent_error_samples.npz", **raw_arrays)
        _save_plots(
            root,
            equalizer,
            trace_rows,
            artifact_by_waveform,
            histogram_by_waveform,
            int(config["model_snr_db"]),
        )
        if equalizer == "MMSE":
            replot_covariance_diagnostics(root, equalizer)
    finally:
        model.close()
