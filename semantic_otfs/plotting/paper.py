"""Replot imported Magazine figures from saved NPZ/CSV artifacts only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


PAPER_HEIGHT = 2.35
PAPER_WIDTH = 1.5 * PAPER_HEIGHT
WAVEFORM_COLORS = {"OFDM": "#1f77b4", "DFT-S-OFDM": "#ff7f0e", "DUP": "#2ca02c"}
WAVEFORM_LABELS = {"OFDM": "OFDM", "DFT-S-OFDM": "DFT-S", "DUP": "Spreading"}


def plot_magazine_papr_run(
    run_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    figure_size: tuple[float, float] | None = None,
    compact: bool = False,
):
    run_dir = Path(run_dir)
    output_dir = run_dir if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = np.load(run_dir / "artifacts.npz")
    source_order = ("imgnt|imgnt", "QAM-16")
    source_labels = {"imgnt|imgnt": "ImageNet", "QAM-16": "16-QAM"}
    source_styles = {"imgnt|imgnt": "-", "QAM-16": "--"}
    waveforms = ("OFDM", "DFT-S-OFDM", "DUP")
    fig, ax = plt.subplots(
        figsize=figure_size or (PAPER_WIDTH, PAPER_HEIGHT), dpi=260
    )
    for source in source_order:
        for waveform in waveforms:
            key = f"{source.replace('|', '__')}__{waveform.replace('-', '_')}"
            values = np.sort(np.asarray(artifacts[key], dtype=np.float64))
            probabilities = 1.0 - np.arange(1, values.size + 1, dtype=np.float64) / values.size
            ax.step(
                values,
                np.maximum(probabilities, 1e-4),
                where="post",
                lw=1.4,
                color=WAVEFORM_COLORS[waveform],
                linestyle=source_styles[source],
                label=f"{source_labels[source]} / {WAVEFORM_LABELS[waveform]}",
            )
    ax.set_title("PAPR CCDF", fontsize=9 if compact else 8)
    ax.set_xlabel("PAPR (dB)", labelpad=2, fontsize=11 if compact else None)
    ax.set_ylabel("CCDF", fontsize=11 if compact else None)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.0)
    ax.grid(True, alpha=0.25)
    if compact:
        waveform_handles = [
            Line2D([0], [0], color=WAVEFORM_COLORS[name], lw=1.4)
            for name in waveforms
        ]
        waveform_legend = ax.legend(
            waveform_handles,
            [WAVEFORM_LABELS[name] for name in waveforms],
            frameon=True,
            facecolor="white",
            framealpha=0.82,
            fontsize=6.8,
            loc="lower right",
            borderaxespad=0.45,
        )
        source_handles = [
            Line2D([0], [0], color="0.2", lw=1.4, linestyle=source_styles[name])
            for name in source_order
        ]
        ax.legend(
            source_handles,
            [source_labels[name] for name in source_order],
            frameon=True,
            facecolor="white",
            framealpha=0.82,
            fontsize=6.8,
            loc="lower left",
            borderaxespad=0.45,
        )
        ax.add_artist(waveform_legend)
        ax.tick_params(axis="both", labelsize=8.5)
    else:
        ax.legend(frameon=True, facecolor="white", framealpha=0.82, fontsize=5.7, ncol=1, loc="lower left", borderaxespad=0.5)
    # Fixed margins keep both the vertical CCDF label and the x-axis title
    # inside the PDF media box (important when the panel is included directly).
    if compact:
        fig.subplots_adjust(left=0.22, right=0.97, top=0.90, bottom=0.18)
    else:
        fig.subplots_adjust(left=0.22, right=0.97, top=0.88, bottom=0.23)
    png = output_dir / "fig_papr_ccdf_focus.png"
    pdf = output_dir / "fig_papr_ccdf_focus.pdf"
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png.resolve()), "pdf": str(pdf.resolve())}


def plot_magazine_symbol_distribution_run(
    run_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    figure_size: tuple[float, float] | None = None,
    compact: bool = False,
):
    run_dir = Path(run_dir)
    output_dir = run_dir if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = np.load(run_dir / "artifacts.npz")
    with (run_dir / "source_kurtosis.csv").open(newline="", encoding="utf-8") as handle:
        saved_kurtosis = {row["source"]: float(row["excess_kurtosis"]) for row in csv.DictReader(handle)}
    source_order = ("cifar|cifar", "imgnt|imgnt", "imgnt|kodak")
    labels = {"cifar|cifar": "CIFAR", "imgnt|imgnt": "ImageNet", "imgnt|kodak": "Kodak"}
    colors = {"cifar|cifar": "#1b9e77", "imgnt|imgnt": "#d95f02", "imgnt|kodak": "#7570b3"}
    fig, ax = plt.subplots(
        figsize=figure_size or (PAPER_WIDTH, PAPER_HEIGHT), dpi=260
    )
    for source in source_order:
        key = source.replace("|", "__").replace("-", "_")
        centers = artifacts[f"{key}__centers"]
        density = artifacts[f"{key}__density"]
        kurtosis = saved_kurtosis[source]
        ax.plot(centers, np.maximum(density, 1e-5), lw=1.7, color=colors[source], label=f"{labels[source]} ({kurtosis:.2f})")
    ax.set_xlabel("Normalized symbol value", fontsize=11 if compact else None)
    ax.set_ylabel("Empirical density", fontsize=11 if compact else None)
    ax.set_title("Symbol Distributions Across AI Models", fontsize=8.5 if compact else 8)
    ax.set_xlim(-5.0, 5.0)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, None)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5 if compact else 7)
    if compact:
        ax.tick_params(axis="both", labelsize=8.5)
        fig.subplots_adjust(left=0.24, right=0.97, top=0.90, bottom=0.19)
    else:
        fig.tight_layout()
    png = output_dir / "fig_symbol_component_distributions.png"
    pdf = output_dir / "fig_symbol_component_distributions.pdf"
    fig.savefig(png, bbox_inches=None if compact else "tight")
    fig.savefig(pdf, bbox_inches=None if compact else "tight")
    plt.close(fig)
    return {"png": str(png.resolve()), "pdf": str(pdf.resolve())}


def plot_magazine_time_distribution_run(
    run_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    figure_size: tuple[float, float] | None = None,
):
    run_dir = Path(run_dir)
    output_dir = run_dir if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = np.load(run_dir / "artifacts.npz")
    waveforms = ("OFDM", "DFT-S-OFDM", "DUP")
    fig, ax = plt.subplots(
        figsize=figure_size or (1.5 * 2.3, 2.3),
        dpi=260,
    )
    centers = None
    for waveform in waveforms:
        key = waveform.replace("-", "_")
        centers = artifacts[f"{key}__centers"]
        density = artifacts[f"{key}__density"]
        ax.plot(centers, np.maximum(density, 1e-5), lw=1.7, color=WAVEFORM_COLORS[waveform], label=WAVEFORM_LABELS[waveform])
    gaussian = (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * np.asarray(centers) ** 2)
    ax.plot(centers, np.maximum(gaussian, 1e-5), lw=1.6, ls="--", color="black", label="Gaussian", zorder=10)
    ax.set_title("Time-Domain Real-Sample Distributions", fontsize=8)
    ax.set_xlabel("Normalized real sample value")
    ax.set_ylabel("Empirical density")
    ax.set_xlim(-5.0, 5.0)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, None)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    png = output_dir / "fig_time_domain_real_distributions.png"
    pdf = output_dir / "fig_time_domain_real_distributions.pdf"
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png.resolve()), "pdf": str(pdf.resolve())}


def plot_magazine_tf_noise_run(run_dir: str | Path):
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    artifacts = np.load(run_dir / "tf_noise_maps.npz")
    names = [str(item["name"]) for item in metadata["configs"]]
    maps = {name: artifacts[f"{name}_snr_map_db"] for name in names}
    titles = {"raw": "Post-EQ TF SNR Map (OFDM)", "DUP": "TF SNR (DUP)", "DFT-S-OFDM": "TF SNR (DFT-S-OFDM)"}
    if len(names) == 1:
        fig = plt.figure(figsize=(PAPER_HEIGHT, PAPER_HEIGHT), dpi=260, constrained_layout=True)
        grid = fig.add_gridspec(1, 2, width_ratios=[18, 1.8])
        axes = [fig.add_subplot(grid[0, 0])]
        color_axis = fig.add_subplot(grid[0, 1])
    else:
        fig, raw_axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.0), dpi=220, squeeze=False)
        axes = list(raw_axes[0])
        color_axis = None
    finite = np.concatenate([np.asarray(maps[name]).reshape(-1) for name in names])
    finite = finite[np.isfinite(finite)]
    vmin = float(np.percentile(finite, 5)) if finite.size else 0.0
    vmax = float(np.percentile(finite, 99)) if finite.size else 1.0
    if vmax <= vmin:
        vmax = vmin + 1e-3
    color_map = plt.cm.magma.copy()
    color_map.set_bad(color="#d9d9d9")
    image = None
    for axis, name in zip(axes, names):
        image = axis.imshow(np.asarray(maps[name], dtype=np.float32).T, aspect="auto", origin="lower", cmap=color_map, vmin=vmin, vmax=vmax)
        axis.set_title(titles.get(name, name), fontsize=8 if len(names) == 1 else 10)
        axis.set_xlabel("OFDM symbol index")
        axis.set_ylabel("Subcarrier")
    color_bar = fig.colorbar(image, cax=color_axis, ax=None if color_axis is not None else axes, shrink=0.92)
    color_bar.set_label("Post-EQ SNR (dB)")
    png = run_dir / "tf_snr_maps.png"
    pdf = run_dir / "tf_snr_maps.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png.resolve()), "pdf": str(pdf.resolve())}
