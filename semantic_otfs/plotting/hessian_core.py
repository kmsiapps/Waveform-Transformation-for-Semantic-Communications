import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np

from semantic_otfs.files import read_csv


PAPER_TOP_ROW_SQUARE_SIDE_IN = 2.3

MAP_KEYS = [
    ("correlation_map", "Abs Feature Block 2nd-order stats.", "viridis"),
    ("hessian_map", "Abs Loss Hessian", "magma"),
    ("permuted_correlation_map", "Abs Permuted z 2nd-order stats.", "viridis"),
    ("sorted_permuted_correlation_map", "Abs Sorted-Perm z 2nd-order stats.", "viridis"),
    ("seppermuted_correlation_map", "Abs Separable-Perm z 2nd-order stats.", "viridis"),
    ("spatial_permuted_correlation_map", "Abs Spatial-Perm z 2nd-order stats.", "viridis"),
    ("channel_permuted_correlation_map", "Abs Channel-Perm z 2nd-order stats.", "viridis"),
    ("awgn_cov_map", "Abs AWGN 2nd-order stats.", "cividis"),
    ("structured_cov_map", "Abs Input-Dependent 2nd-order stats.", "cividis"),
    ("permuted_cov_map", "Abs Permuted 2nd-order stats.", "cividis"),
    ("sorted_permuted_cov_map", "Abs Sorted-Perm 2nd-order stats.", "cividis"),
    ("seppermuted_cov_map", "Abs Separable-Perm 2nd-order stats.", "cividis"),
    ("spatial_permuted_cov_map", "Abs Spatial-Perm 2nd-order stats.", "cividis"),
    ("channel_permuted_cov_map", "Abs Channel-Perm 2nd-order stats.", "cividis"),
]


_read_csv = read_csv


def _save_abs_hessian_square_pdf(fig_dir, artifacts):
    hessian_map = artifacts["hessian_map"]
    return _save_hessian_square_pdf(
        fig_dir / "abs_loss_hessian_square.pdf",
        hessian_map,
        log_scale=False,
    )


def _save_hessian_square_pdf(out_path, hessian_map, log_scale=False):
    height, width = hessian_map.shape
    tick_count = min(max(height, width), 5)
    y_ticks = np.unique(np.linspace(0, height - 1, tick_count, dtype=int))
    x_ticks = np.unique(np.linspace(0, width - 1, tick_count, dtype=int))

    fig = plt.figure(
        figsize=(PAPER_TOP_ROW_SQUARE_SIDE_IN, PAPER_TOP_ROW_SQUARE_SIDE_IN),
        dpi=300,
    )
    gs = fig.add_gridspec(1, 2, width_ratios=(1.0, 0.055), wspace=0.06)
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    # Leave a real text margin to the right of the colorbar.  At 2.3 inches,
    # the former right=0.93 layout clipped scientific-notation tick labels.
    fig.subplots_adjust(left=0.22, right=0.84, bottom=0.17, top=0.90)

    imshow_kwargs = {
        "cmap": "magma",
        "interpolation": "nearest",
    }
    if log_scale:
        positive = hessian_map[hessian_map > 0]
        if positive.size > 0:
            imshow_kwargs["norm"] = LogNorm(vmin=float(np.min(positive)), vmax=float(np.max(positive)))
    im = ax.imshow(hessian_map, **imshow_kwargs)
    ax.set_box_aspect(1)
    ax.set_xlabel("W")
    ax.set_ylabel("H")
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.tick_params(labelsize=7)
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=6)
    cbar.ax.yaxis.get_offset_text().set_size(6)

    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _save_raw_hessian_square_variants(fig_dir, artifacts):
    if "raw_hessian_map" not in artifacts.files:
        return {}
    raw_hessian_map = artifacts["raw_hessian_map"]
    return {
        "abs_loss_hessian_raw_square_pdf": _save_hessian_square_pdf(
            fig_dir / "abs_loss_hessian_raw_square.pdf",
            raw_hessian_map,
            log_scale=False,
        ),
        "abs_loss_hessian_raw_log_square_pdf": _save_hessian_square_pdf(
            fig_dir / "abs_loss_hessian_raw_log_square.pdf",
            raw_hessian_map,
            log_scale=True,
        ),
    }


def _save_normalized_channel_profiles_square_pdf(fig_dir, artifacts):
    channels = np.arange(artifacts["norm_hessian_profile"].size)

    fig, ax = plt.subplots(
        figsize=(PAPER_TOP_ROW_SQUARE_SIDE_IN, PAPER_TOP_ROW_SQUARE_SIDE_IN),
        dpi=300,
    )
    fig.subplots_adjust(left=0.2, right=0.98, bottom=0.18, top=0.98)
    ax.set_box_aspect(1)
    ax.plot(
        channels,
        artifacts["norm_hessian_profile"],
        "-",
        color="tab:red",
        lw=1.8,
        label="Hessian",
    )
    ax.plot(
        channels,
        artifacts["norm_cov_profile"],
        color="tab:blue",
        lw=2.1,
        linestyle=(0, (1.0, 1.1)),
        label="Input 2nd-order stats.",
    )
    ax.plot(
        channels,
        artifacts["norm_permuted_cov_profile"],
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

    out_path = fig_dir / "channel_profiles_normalized_square.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def load_hessian_run(run_dir):
    run_dir = Path(run_dir).resolve()
    with open(run_dir / "summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    artifacts = np.load(run_dir / "artifacts.npz")
    return {
        "run_dir": run_dir,
        "summary": summary,
        "artifacts": artifacts,
        "alignment_rows": _read_csv(run_dir / "alignment_stats.csv"),
        "trace_rows": _read_csv(run_dir / "trace_stats.csv"),
        "noise_rows": _read_csv(run_dir / "noise_psnr_samples.csv"),
    }


def save_hessian_plots(run_dir):
    data = load_hessian_run(run_dir)
    run_dir = data["run_dir"]
    summary = data["summary"]
    artifacts = data["artifacts"]
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    target_h = int(summary["target_h"])
    target_w = int(summary["target_w"])
    target_ch = int(summary["target_channel"])

    fig, axes = plt.subplots(2, 7, figsize=(30, 8), dpi=150)
    for ax, (key, title, cmap) in zip(axes.reshape(-1), MAP_KEYS):
        im = ax.imshow(artifacts[key], cmap=cmap)
        ax.set_title(f"{title} @ ({target_h}, {target_w})")
        ax.set_xlabel("W")
        ax.set_ylabel("H")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fig_dir / "maps.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    abs_hessian_square_pdf = _save_abs_hessian_square_pdf(fig_dir, artifacts)
    raw_hessian_square_paths = _save_raw_hessian_square_variants(fig_dir, artifacts)

    channels = np.arange(artifacts["channel_hessian_profile"].size)
    fig, ax1 = plt.subplots(figsize=(7, 4), dpi=150)
    l1 = ax1.plot(channels, artifacts["channel_hessian_profile"], color="tab:red", label="Abs Hessian channel profile")
    ax1.set_xlabel("Channel index (real/imag split)")
    ax1.set_ylabel("Abs Hessian", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax2 = ax1.twinx()
    l2 = ax2.plot(channels, artifacts["channel_cov_profile"], color="tab:blue", label="Abs input channel 2nd-order statistics")
    l3 = ax2.plot(channels, artifacts["permuted_channel_cov_profile"], color="tab:green", label="Abs permuted-z 2nd-order statistics")
    ax2.set_ylabel("Abs 2nd-order statistics", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax1.legend(l1 + l2 + l3, [line.get_label() for line in l1 + l2 + l3], loc="upper right", frameon=False)
    ax1.set_title(f"Channel Profiles, spatially averaged target ch={target_ch}")
    fig.tight_layout()
    fig.savefig(fig_dir / "channel_profiles.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(channels, artifacts["norm_hessian_profile"], "-", color="tab:red", label="Normalized Hessian profile")
    ax.plot(channels, artifacts["norm_cov_profile"], "--", color="tab:blue", label="Normalized input 2nd-order statistics")
    ax.plot(channels, artifacts["norm_permuted_cov_profile"], ":", color="tab:green", label="Normalized permuted-z 2nd-order statistics")
    ax.set_xlabel("Channel index (real/imag split)")
    ax.set_ylabel("Normalized magnitude")
    ax.set_ylim(bottom=0.0)
    ax.set_title(f"Mean-Normalized Channel Profiles, spatially averaged target ch={target_ch}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "channel_profiles_normalized.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    normalized_channel_profiles_square_pdf = _save_normalized_channel_profiles_square_pdf(fig_dir, artifacts)

    noise_rows = data["noise_rows"]
    noise_labels = list(dict.fromkeys(row["label"] for row in noise_rows))
    grouped = []
    for label in noise_labels:
        grouped.append([float(row["psnr_db"]) for row in noise_rows if row["label"] == label])
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.boxplot(grouped, labels=noise_labels)
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Equal-Power Latent Noise Comparison")
    fig.tight_layout()
    fig.savefig(fig_dir / "noise_boxplot.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    trace_rows = data["trace_rows"]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.bar([row["label"] for row in trace_rows], [float(row["trace_q_ce"]) for row in trace_rows])
    ax.set_ylabel(r"Estimated $\mathrm{Tr}(Q C_e)$")
    ax.set_title(r"Estimated $\mathrm{Tr}(Q C_e)$ by Noise Type")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(fig_dir / "trace_qce.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    return {
        "maps": str((fig_dir / "maps.png").resolve()),
        "abs_loss_hessian_square_pdf": str(abs_hessian_square_pdf.resolve()),
        **{key: str(path.resolve()) for key, path in raw_hessian_square_paths.items()},
        "channel_profiles": str((fig_dir / "channel_profiles.png").resolve()),
        "channel_profiles_normalized": str((fig_dir / "channel_profiles_normalized.png").resolve()),
        "channel_profiles_normalized_square_pdf": str(normalized_channel_profiles_square_pdf.resolve()),
        "noise_boxplot": str((fig_dir / "noise_boxplot.png").resolve()),
        "trace_qce": str((fig_dir / "trace_qce.png").resolve()),
    }
