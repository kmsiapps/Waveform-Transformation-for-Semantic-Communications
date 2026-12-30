import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from semantic_otfs.files import read_csv

TRACE_SUMMARY_TARGET_ESNR_DB = 10.0
TRACE_SUMMARY_ESNR_TOL_DB = 0.5
PAPER_TOP_ROW_SQUARE_SIDE_IN = 2.3


_read_csv_rows = read_csv


def load_otfs_run(run_dir):
    run_dir = Path(run_dir).resolve()
    scatter_csv = run_dir / "scatter_points.csv"
    summary_csv = run_dir / "summary.csv"
    config_json = run_dir / "config.json"

    if not scatter_csv.exists():
        raise FileNotFoundError(f"scatter_points.csv not found: {scatter_csv}")
    if not summary_csv.exists():
        raise FileNotFoundError(f"summary.csv not found: {summary_csv}")
    if not config_json.exists():
        raise FileNotFoundError(f"config.json not found: {config_json}")

    with open(config_json, "r", encoding="utf-8") as f:
        config = json.load(f)

    awgn_baseline_csv = run_dir / "awgn_baseline.csv"
    trace_stats_csv = run_dir / "trace_stats.csv"
    trace_cov_alignment_csv = run_dir / "trace_cov_alignment.csv"
    trace_artifacts_npz = run_dir / "trace_artifacts.npz"

    return {
        "run_dir": run_dir,
        "config": config,
        "scatter_rows": _read_csv_rows(scatter_csv),
        "summary_rows": _read_csv_rows(summary_csv),
        "awgn_baseline_rows": _read_csv_rows(awgn_baseline_csv) if awgn_baseline_csv.exists() else [],
        "trace_stats_rows": _read_csv_rows(trace_stats_csv) if trace_stats_csv.exists() else [],
        "trace_cov_alignment_rows": _read_csv_rows(trace_cov_alignment_csv) if trace_cov_alignment_csv.exists() else [],
        "trace_artifacts": np.load(trace_artifacts_npz) if trace_artifacts_npz.exists() else None,
    }


def _to_float(row, key):
    try:
        return float(row[key])
    except Exception:
        return np.nan


def _lowess_predict(xs, ys, x_grid, frac=0.6):
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    x_grid = np.asarray(x_grid, dtype=np.float64)
    n = xs.size
    if n < 3:
        return None

    span = max(3, int(np.ceil(frac * n)))
    out = np.empty_like(x_grid, dtype=np.float64)
    for i, x0 in enumerate(x_grid):
        d = np.abs(xs - x0)
        h = np.partition(d, span - 1)[span - 1]
        h = max(float(h), 1e-12)
        u = np.clip(d / h, 0.0, 1.0)
        w = (1.0 - u**3) ** 3
        x_center = xs - x0
        s0 = np.sum(w)
        s1 = np.sum(w * x_center)
        s2 = np.sum(w * x_center * x_center)
        t0 = np.sum(w * ys)
        t1 = np.sum(w * ys * x_center)
        det = s0 * s2 - s1 * s1
        if abs(det) < 1e-12:
            out[i] = t0 / max(s0, 1e-12)
        else:
            beta0 = (t0 * s2 - t1 * s1) / det
            out[i] = beta0
    return out


def _fit_curve_bootstrap(xs, ys, x_grid, n_boot=200, seed=0, frac=0.6):
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    keep = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[keep]
    ys = ys[keep]
    if xs.size < 3:
        return None, None

    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    rng = np.random.default_rng(int(seed))
    preds = []
    for _ in range(int(max(20, n_boot))):
        idx = rng.integers(0, xs.size, size=xs.size)
        xb = xs[idx]
        yb = ys[idx]
        order_b = np.argsort(xb)
        xb = xb[order_b]
        yb = yb[order_b]
        if np.unique(xb).size < 3:
            continue
        pred = _lowess_predict(xb, yb, x_grid, frac=frac)
        if pred is not None:
            preds.append(pred)
    if not preds:
        pred = _lowess_predict(xs, ys, x_grid, frac=frac)
        if pred is None:
            return None, None
        return pred, np.zeros_like(pred)
    preds = np.asarray(preds, dtype=np.float64)
    return np.mean(preds, axis=0), np.std(preds, axis=0)


def _fit_poly_bootstrap(xs, ys, x_grid, degree=3, n_boot=200, seed=0):
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    keep = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[keep]
    ys = ys[keep]
    if xs.size < degree + 1:
        return None, None

    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    rng = np.random.default_rng(int(seed))
    preds = []
    for _ in range(int(max(20, n_boot))):
        idx = rng.integers(0, xs.size, size=xs.size)
        xb = xs[idx]
        yb = ys[idx]
        if np.unique(xb).size < degree + 1:
            continue
        coeff = np.polyfit(xb, yb, deg=degree)
        preds.append(np.polyval(coeff, x_grid))
    if not preds:
        coeff = np.polyfit(xs, ys, deg=degree)
        pred = np.polyval(coeff, x_grid)
        return pred, np.zeros_like(pred)
    preds = np.asarray(preds, dtype=np.float64)
    return np.mean(preds, axis=0), np.std(preds, axis=0)


def _fit_poly_predict(xs, ys, x_grid, degree=3):
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    x_grid = np.asarray(x_grid, dtype=np.float64)
    keep = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[keep]
    ys = ys[keep]
    if xs.size < 2:
        return None
    deg = int(min(max(1, degree), xs.size - 1))
    coeff = np.polyfit(xs, ys, deg=deg)
    return np.polyval(coeff, x_grid)


def _plot_awgn_cubic_baseline(ax, awgn_baseline_rows):
    if not awgn_baseline_rows:
        return False
    bx = np.array([_to_float(row, "esnr_db") for row in awgn_baseline_rows], dtype=np.float64)
    by = np.array([_to_float(row, "psnr_mean_db") for row in awgn_baseline_rows], dtype=np.float64)
    keep = np.isfinite(bx) & np.isfinite(by)
    bx = bx[keep]
    by = by[keep]
    if bx.size < 2:
        return False
    x_grid = np.linspace(np.min(bx), np.max(bx), 160, dtype=np.float64)
    y_grid = _fit_poly_predict(bx, by, x_grid, degree=3)
    if y_grid is None:
        return False
    ax.plot(x_grid, y_grid, color="0.45", lw=1.1, ls="--", alpha=0.95, label="AWGN")
    return True


def _save_curve_summary_cubic_square_pdf(fig_dir, scatter_rows, awgn_baseline_rows, cfg_names, color_map):
    labels = [name for name in cfg_names if "Q" not in str(name)]
    if not labels:
        return None

    fig, ax = plt.subplots(figsize=(PAPER_TOP_ROW_SQUARE_SIDE_IN, 1.5 * PAPER_TOP_ROW_SQUARE_SIDE_IN), dpi=300)
    _plot_awgn_cubic_baseline(ax, awgn_baseline_rows)
    plotted = False
    for i, name in enumerate(labels):
        xs = np.array([_to_float(row, "esnr_db") for row in scatter_rows if row["config"] == name], dtype=np.float64)
        ys = np.array([_to_float(row, "psnr_db") for row in scatter_rows if row["config"] == name], dtype=np.float64)
        keep = np.isfinite(xs) & np.isfinite(ys)
        xs = xs[keep]
        ys = ys[keep]
        if xs.size < 4:
            continue
        x_grid = np.linspace(np.min(xs), np.max(xs), 120, dtype=np.float64)
        y_mean, y_std = _fit_poly_bootstrap(xs, ys, x_grid, degree=3, n_boot=300, seed=2000 + i)
        if y_mean is None:
            continue
        color = color_map[name]
        ax.scatter(xs, ys, s=8, alpha=0.16, color=color)
        ax.plot(x_grid, y_mean, color=color, lw=0.95, label=name)
        ax.fill_between(x_grid, y_mean - y_std, y_mean + y_std, color=color, alpha=0.12)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel("ESNR (dB)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_xlim(9.0, 11.0)
    ax.set_ylim(27.0, 29.0)
    ax.grid(True, alpha=0.25)
    ax.legend(
        frameon=False,
        fontsize=7,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=3,
        columnspacing=1.0,
        handlelength=2.2,
    )
    fig.subplots_adjust(bottom=0.33)
    out_path = fig_dir / "curve_summary_cubic_square.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


def _set_axes_from_awgn(ax, awgn_baseline_rows, x_pad=0.5, y_pad=0.5):
    if not awgn_baseline_rows:
        return
    bx = np.array([_to_float(row, "esnr_db") for row in awgn_baseline_rows], dtype=np.float64)
    by = np.array([_to_float(row, "psnr_mean_db") for row in awgn_baseline_rows], dtype=np.float64)
    keep = np.isfinite(bx) & np.isfinite(by)
    bx = bx[keep]
    by = by[keep]
    if bx.size == 0:
        return
    ax.set_xlim(float(np.min(bx) - x_pad), float(np.max(bx) + x_pad))
    ax.set_ylim(float(np.min(by) - y_pad), float(np.max(by) + y_pad))


def _matched_trace_arrays(scatter_rows, cfg_names, value_key, target_esnr_db=10.0, esnr_tol_db=0.5):
    by_cfg = {name: {} for name in cfg_names}
    for row in scatter_rows:
        cfg = row.get("config")
        if cfg not in by_cfg:
            continue
        trial_id = str(row.get("trial_id"))
        esnr_db = _to_float(row, "esnr_db")
        value = _to_float(row, value_key)
        if np.isfinite(esnr_db) and np.isfinite(value) and abs(esnr_db - float(target_esnr_db)) <= float(esnr_tol_db):
            by_cfg[cfg][trial_id] = (esnr_db, value)
    valid_sets = [set(v.keys()) for v in by_cfg.values() if v]
    if not valid_sets:
        return {}, np.array([], dtype=np.float64)
    common_trial_ids = sorted(set.intersection(*valid_sets), key=lambda x: int(x))
    if not common_trial_ids:
        return {}, np.array([], dtype=np.float64)
    out = {}
    snr_ref = []
    ref_cfg = next(name for name in cfg_names if name in by_cfg and by_cfg[name])
    for trial_id in common_trial_ids:
        snr_ref.append(by_cfg[ref_cfg][trial_id][0])
    for cfg in cfg_names:
        out[cfg] = np.array([by_cfg[cfg][trial_id][1] for trial_id in common_trial_ids], dtype=np.float64)
    return out, np.array(snr_ref, dtype=np.float64)


def _save_trace_summary_square_pdf(fig_dir, labels, trace_mean, trace_std, mse_mean, mse_std, bar_colors):
    keep = ["Q" not in label for label in labels]
    labels = [label for label, flag in zip(labels, keep) if flag]
    trace_mean = trace_mean[keep]
    trace_std = trace_std[keep]
    mse_mean = mse_mean[keep]
    mse_std = mse_std[keep]
    bar_colors = [color for color, flag in zip(bar_colors, keep) if flag]

    fig, ax = plt.subplots(
        figsize=(PAPER_TOP_ROW_SQUARE_SIDE_IN, PAPER_TOP_ROW_SQUARE_SIDE_IN),
        dpi=300,
    )
    fig.subplots_adjust(left=0.3, right=0.98, bottom=0.2, top=0.98)
    ax.set_box_aspect(1)

    label_offsets = {
        "raw": (-10, 10, "right"),
        "D": (-12, 14, "right"),
        "P": (-2, 12, "center"),
        "Q": (8, 10, "left"),
        "DQ": (9, 3, "left"),
        "U": (9, -2, "left"),
        "UP": (10, 10, "left"),
        "DUP": (10, -10, "left"),
        "DUQ": (10, -20, "left"),
    }

    for i, (label, color) in enumerate(zip(labels, bar_colors)):
        x = trace_mean[i]
        y = mse_mean[i]
        ax.scatter(x, y, s=34, color=color, edgecolor="white", linewidth=0.4, zorder=3)
        dx, dy, ha = label_offsets.get(label, (8, 0.0, "left"))
        ax.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=5.8,
            ha=ha,
            va="center",
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.7},
            arrowprops={"arrowstyle": "-", "lw": 0.45, "color": "0.55", "alpha": 0.7},
        )

    trace_pad = max(0.06 * float(np.ptp(trace_mean)), 1e-12)
    mse_pad = max(0.08 * float(np.ptp(mse_mean)), 1e-12)
    ax.set_xlim(
        float(np.min(trace_mean - trace_std) - trace_pad),
        float(np.max(trace_mean + trace_std) + trace_pad),
    )
    ax.set_ylim(
        float(np.min(mse_mean - mse_std) - mse_pad),
        float(np.max(mse_mean + mse_std) + mse_pad),
    )

    if len(trace_mean) >= 2:
        coeff = np.polyfit(trace_mean, mse_mean, deg=1)
        x_line = np.array(ax.get_xlim(), dtype=np.float64)
        y_line = np.polyval(coeff, x_line)
        ax.plot(x_line, y_line, "--", color="0.45", lw=1.1, zorder=1)

    ax.set_xlabel(r"$\mathrm{Tr}(Q C_e)$")
    ax.set_ylabel("Decoder MSE", labelpad=2)
    ax.tick_params(axis="both", labelsize=7)
    ax.tick_params(axis="x", labelrotation=25)
    for tick in ax.get_xticklabels():
        tick.set_horizontalalignment("right")
    ax.grid(True, alpha=0.25)

    out_path = fig_dir / "trace_summary_square.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _save_trace_cov_maps(fig_dir, cfg_names, trace_artifacts, color_map):
    if trace_artifacts is None:
        return None
    labels = [cfg for cfg in cfg_names if f"{cfg}_q_diag_map" in trace_artifacts.files]
    if not labels:
        return None

    fig, axes = plt.subplots(len(labels), 4, figsize=(8.4, 2.1 * len(labels)), dpi=160)
    if len(labels) == 1:
        axes = np.asarray([axes])
    col_specs = [
        ("q_diag_map", r"$Q$ diag", "magma"),
        ("e_cov_map", r"Mean sq. $e$", "viridis"),
        ("rx_cov_map", r"Mean sq. $Rs$", "viridis"),
        ("n_cov_map", r"Mean sq. $n$", "viridis"),
    ]
    for row_idx, cfg in enumerate(labels):
        for col_idx, (suffix, title, cmap) in enumerate(col_specs):
            ax = axes[row_idx, col_idx]
            arr = trace_artifacts[f"{cfg}_{suffix}"]
            im = ax.imshow(arr, cmap=cmap, interpolation="nearest")
            if row_idx == 0:
                ax.set_title(title)
            if col_idx == 0:
                ax.set_ylabel(cfg)
            ax.set_xticks([])
            ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path = fig_dir / "trace_cov_maps.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_trace_gh_maps(fig_dir, trace_artifacts):
    if trace_artifacts is None:
        return None
    required = [
        "gh_reference_config_name",
        "gh_frob_map",
        "gh_minus_i_frob_map",
        "gh_offdiag_power_map",
    ]
    if any(key not in trace_artifacts.files for key in required):
        return None

    ref_cfg = str(np.asarray(trace_artifacts["gh_reference_config_name"]).reshape(-1)[0])
    col_specs = [
        ("gh_frob_map", r"$\|GH\|_F$"),
        ("gh_minus_i_frob_map", r"$\|GH-I\|_F$"),
        ("gh_offdiag_power_map", r"Offdiag power$(GH)$"),
    ]
    fig, axes = plt.subplots(1, len(col_specs), figsize=(10.8, 3.2), dpi=150)
    for ax, (key, title) in zip(np.atleast_1d(axes), col_specs):
        arr = np.asarray(trace_artifacts[key], dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size:
            vmin = float(np.percentile(finite, 1.0))
            vmax = float(np.percentile(finite, 99.0))
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                vmin = float(np.min(finite))
                vmax = float(np.max(finite))
        else:
            vmin = None
            vmax = None
        im = ax.imshow(arr, aspect="auto", cmap="magma", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("Subcarrier index")
        ax.set_ylabel("Time-bin index")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(f"Mean GH Maps ({ref_cfg})", y=1.02)
    fig.tight_layout()
    out_path = fig_dir / "trace_gh_maps.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_trace_channel_energy_profiles(fig_dir, cfg_names, trace_artifacts, color_map):
    if trace_artifacts is None:
        return None
    labels = [cfg for cfg in cfg_names if f"{cfg}_e_channel_power" in trace_artifacts.files]
    if not labels:
        return None

    fig, axes = plt.subplots(len(labels), 1, figsize=(8.4, 1.65 * len(labels)), dpi=160, sharex=True)
    if len(labels) == 1:
        axes = [axes]

    for ax, cfg in zip(axes, labels):
        e_power = np.asarray(trace_artifacts[f"{cfg}_e_channel_power"], dtype=np.float64)
        rx_power = np.asarray(trace_artifacts[f"{cfg}_rx_channel_power"], dtype=np.float64)
        n_power = np.asarray(trace_artifacts[f"{cfg}_n_channel_power"], dtype=np.float64)
        x = np.arange(e_power.size, dtype=np.int32)
        ax.plot(x, e_power, color="tab:blue", lw=1.2, label=r"$e$")
        ax.plot(x, rx_power, color="tab:orange", lw=1.0, label=r"$Rs$")
        ax.plot(x, n_power, color="tab:green", lw=1.0, label=r"$n$")
        ax.set_ylabel(cfg)
        ax.grid(True, alpha=0.2)

    axes[0].legend(frameon=False, ncol=3, loc="upper right")
    axes[-1].set_xlabel("Real/imag-split latent channel index")
    fig.tight_layout()
    out_path = fig_dir / "trace_channel_energy_profiles.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_trace_energy_fraction_plot(fig_dir, cfg_names, trace_artifacts, color_map):
    if trace_artifacts is None:
        return None
    labels = [cfg for cfg in cfg_names if f"{cfg}_e_total_power" in trace_artifacts.files]
    if not labels:
        return None

    rx_frac = []
    n_frac = []
    for cfg in labels:
        e_total = float(np.asarray(trace_artifacts[f"{cfg}_e_total_power"]).reshape(-1)[0])
        rx_total = float(np.asarray(trace_artifacts[f"{cfg}_rx_total_power"]).reshape(-1)[0])
        n_total = float(np.asarray(trace_artifacts[f"{cfg}_n_total_power"]).reshape(-1)[0])
        denom = max(e_total, 1e-12)
        rx_frac.append(rx_total / denom)
        n_frac.append(n_total / denom)

    xs = np.arange(len(labels), dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8.4, 4.0), dpi=160)
    ax.bar(xs, rx_frac, color="tab:orange", alpha=0.85, label=r"$\|Rs\|^2 / \mathbb{E}\|e\|^2$")
    ax.bar(xs, n_frac, bottom=rx_frac, color="tab:green", alpha=0.85, label=r"$\mathbb{E}\|n\|^2 / \mathbb{E}\|e\|^2$")
    ax.set_xticks(xs, labels, rotation=20, ha="right")
    ax.set_ylabel(r"Fraction of total error power")
    ax.set_ylim(0.0, max(1.05, 1.05 * np.max(np.asarray(rx_frac) + np.asarray(n_frac))))
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path = fig_dir / "trace_energy_fractions.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_trace_q_exact_decomp(fig_dir, cfg_names, trace_artifacts, color_map):
    if trace_artifacts is None:
        return None
    labels = [cfg for cfg in cfg_names if f"{cfg}_trace_q_e" in trace_artifacts.files]
    if not labels:
        return None

    q_e = np.array([float(np.asarray(trace_artifacts[f"{cfg}_trace_q_e"]).reshape(-1)[0]) for cfg in labels], dtype=np.float64)
    q_rx = np.array([float(np.asarray(trace_artifacts[f"{cfg}_trace_q_rx"]).reshape(-1)[0]) for cfg in labels], dtype=np.float64)
    q_n = np.array([float(np.asarray(trace_artifacts[f"{cfg}_trace_q_n"]).reshape(-1)[0]) for cfg in labels], dtype=np.float64)
    denom = np.maximum(q_e, 1e-12)
    q_rx_frac = q_rx / denom
    q_n_frac = q_n / denom

    xs = np.arange(len(labels), dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), dpi=160)

    axes[0].bar(xs, q_rx, color="tab:orange", alpha=0.85, label=r"$\mathbb{E}[Rs^\top Q Rs]$")
    axes[0].bar(xs, q_n, bottom=q_rx, color="tab:green", alpha=0.85, label=r"$\mathbb{E}[n^\top Q n]$")
    axes[0].plot(xs, q_e, "ko", ms=3.5, label=r"$\mathbb{E}[e^\top Q e]$")
    axes[0].set_xticks(xs, labels, rotation=20, ha="right")
    axes[0].set_ylabel("Exact Q-weighted contribution")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].bar(xs, q_rx_frac, color="tab:orange", alpha=0.85, label=r"$Rs$ term")
    axes[1].bar(xs, q_n_frac, bottom=q_rx_frac, color="tab:green", alpha=0.85, label=r"$n$ term")
    axes[1].set_xticks(xs, labels, rotation=20, ha="right")
    axes[1].set_ylabel("Fraction of exact total")
    axes[1].set_ylim(0.0, max(1.05, 1.05 * np.max(q_rx_frac + q_n_frac)))
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out_path = fig_dir / "trace_q_exact_decomp.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_trace_fraction_compare(fig_dir, cfg_names, trace_artifacts, color_map):
    if trace_artifacts is None:
        return None
    labels = [
        cfg for cfg in cfg_names
        if f"{cfg}_e_total_power" in trace_artifacts.files and f"{cfg}_trace_q_e" in trace_artifacts.files
    ]
    if not labels:
        return None

    e_rx_frac = []
    e_n_frac = []
    q_rx_frac = []
    q_n_frac = []
    for cfg in labels:
        e_total = float(np.asarray(trace_artifacts[f"{cfg}_e_total_power"]).reshape(-1)[0])
        rx_total = float(np.asarray(trace_artifacts[f"{cfg}_rx_total_power"]).reshape(-1)[0])
        n_total = float(np.asarray(trace_artifacts[f"{cfg}_n_total_power"]).reshape(-1)[0])
        q_e = float(np.asarray(trace_artifacts[f"{cfg}_trace_q_e"]).reshape(-1)[0])
        q_rx = float(np.asarray(trace_artifacts[f"{cfg}_trace_q_rx"]).reshape(-1)[0])
        q_n = float(np.asarray(trace_artifacts[f"{cfg}_trace_q_n"]).reshape(-1)[0])
        e_denom = max(e_total, 1e-12)
        q_denom = max(q_e, 1e-12)
        e_rx_frac.append(rx_total / e_denom)
        e_n_frac.append(n_total / e_denom)
        q_rx_frac.append(q_rx / q_denom)
        q_n_frac.append(q_n / q_denom)

    xs = np.arange(len(labels), dtype=np.float64)
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=160, sharey=True)

    axes[0].bar(xs - width / 2, e_rx_frac, width=width, color="tab:orange", alpha=0.85, label="in $e$")
    axes[0].bar(xs + width / 2, q_rx_frac, width=width, color="tab:red", alpha=0.85, label="in $\mathrm{Tr}$")
    axes[0].set_title(r"$Rs$ fraction")
    axes[0].set_xticks(xs, labels, rotation=20, ha="right")
    axes[0].set_ylabel("Fraction")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].bar(xs - width / 2, e_n_frac, width=width, color="tab:green", alpha=0.85, label="in $e$")
    axes[1].bar(xs + width / 2, q_n_frac, width=width, color="tab:blue", alpha=0.85, label="in $\mathrm{Tr}$")
    axes[1].set_title(r"$n$ fraction")
    axes[1].set_xticks(xs, labels, rotation=20, ha="right")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(frameon=False)

    ymax = max(np.max(e_rx_frac), np.max(e_n_frac), np.max(q_rx_frac), np.max(q_n_frac))
    axes[0].set_ylim(0.0, max(1.05, 1.05 * ymax))
    fig.tight_layout()
    out_path = fig_dir / "trace_fraction_compare.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_trace_scalar_align_compare(fig_dir, cfg_names, trace_artifacts, color_map):
    if trace_artifacts is None:
        return None
    labels = [
        cfg for cfg in cfg_names
        if f"{cfg}_salign_total_power" in trace_artifacts.files and f"{cfg}_trace_q_salign" in trace_artifacts.files
    ]
    if not labels:
        return None

    e_salign_frac = []
    e_sortho_frac = []
    q_salign_frac = []
    q_sortho_frac = []
    for cfg in labels:
        e_total = float(np.asarray(trace_artifacts[f"{cfg}_e_total_power"]).reshape(-1)[0])
        salign_total = float(np.asarray(trace_artifacts[f"{cfg}_salign_total_power"]).reshape(-1)[0])
        sortho_total = float(np.asarray(trace_artifacts[f"{cfg}_sortho_total_power"]).reshape(-1)[0])
        q_e = float(np.asarray(trace_artifacts[f"{cfg}_trace_q_e"]).reshape(-1)[0])
        q_salign = float(np.asarray(trace_artifacts[f"{cfg}_trace_q_salign"]).reshape(-1)[0])
        q_sortho = float(np.asarray(trace_artifacts[f"{cfg}_trace_q_sortho"]).reshape(-1)[0])
        e_denom = max(e_total, 1e-12)
        q_denom = max(q_e, 1e-12)
        e_salign_frac.append(salign_total / e_denom)
        e_sortho_frac.append(sortho_total / e_denom)
        q_salign_frac.append(q_salign / q_denom)
        q_sortho_frac.append(q_sortho / q_denom)

    xs = np.arange(len(labels), dtype=np.float64)
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=160, sharey=True)

    axes[0].bar(xs - width / 2, e_salign_frac, width=width, color="tab:orange", alpha=0.85, label="in $e$")
    axes[0].bar(xs + width / 2, q_salign_frac, width=width, color="tab:red", alpha=0.85, label="in $\mathrm{Tr}$")
    axes[0].set_title(r"$c s$ aligned")
    axes[0].set_xticks(xs, labels, rotation=20, ha="right")
    axes[0].set_ylabel("Fraction")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].bar(xs - width / 2, e_sortho_frac, width=width, color="tab:green", alpha=0.85, label="in $e$")
    axes[1].bar(xs + width / 2, q_sortho_frac, width=width, color="tab:blue", alpha=0.85, label="in $\mathrm{Tr}$")
    axes[1].set_title(r"Orthogonal residual")
    axes[1].set_xticks(xs, labels, rotation=20, ha="right")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(frameon=False)

    ymax = max(np.max(e_salign_frac), np.max(e_sortho_frac), np.max(q_salign_frac), np.max(q_sortho_frac))
    axes[0].set_ylim(0.0, max(1.05, 1.05 * ymax))
    fig.tight_layout()
    out_path = fig_dir / "trace_scalar_align_compare.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_trace_scalar_align_maps(fig_dir, cfg_names, trace_artifacts):
    if trace_artifacts is None:
        return None
    labels = [cfg for cfg in cfg_names if f"{cfg}_salign_cov_map" in trace_artifacts.files]
    if not labels:
        return None

    fig, axes = plt.subplots(len(labels), 3, figsize=(7.2, 2.25 * len(labels)), dpi=160)
    if len(labels) == 1:
        axes = np.asarray([axes])

    for row_idx, cfg in enumerate(labels):
        panel_specs = [
            ("e_cov_map", r"Mean sq. $e$"),
            ("salign_cov_map", r"Mean sq. $c s$"),
            ("sortho_cov_map", r"Mean sq. residual"),
        ]
        for col_idx, (suffix, title) in enumerate(panel_specs):
            ax = axes[row_idx, col_idx]
            arr = np.asarray(trace_artifacts[f"{cfg}_{suffix}"], dtype=np.float64)
            vmax = max(float(np.max(arr)), 1e-12)
            im = ax.imshow(arr, cmap="viridis", vmin=0.0, vmax=vmax, interpolation="nearest")
            if row_idx == 0:
                ax.set_title(title)
            if col_idx == 0:
                ax.set_ylabel(cfg)
            ax.set_xticks([])
            ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_path = fig_dir / "trace_scalar_align_maps.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_trace_cov_matrix_grid(fig_dir, cfg_names, trace_artifacts, out_name, col_specs, row_scale=2.3, use_symlog=False):
    if trace_artifacts is None:
        return None
    labels = [cfg for cfg in cfg_names if f"{cfg}_{col_specs[0][0]}" in trace_artifacts.files]
    if not labels:
        return None

    fig, axes = plt.subplots(len(labels), len(col_specs), figsize=(8.8, row_scale * len(labels)), dpi=160)
    if len(labels) == 1:
        axes = np.asarray([axes])

    for row_idx, cfg in enumerate(labels):
        for col_idx, (suffix, title) in enumerate(col_specs):
            ax = axes[row_idx, col_idx]
            arr = np.asarray(trace_artifacts[f"{cfg}_{suffix}"], dtype=np.float64)
            vmax = max(float(np.max(np.abs(arr))), 1e-12)
            if use_symlog:
                linthresh = max(vmax * 0.05, 1e-8)
                norm = mcolors.SymLogNorm(linthresh=linthresh, linscale=1.0, vmin=-vmax, vmax=vmax, base=10.0)
                im = ax.imshow(arr, cmap="coolwarm", norm=norm, interpolation="nearest")
            else:
                im = ax.imshow(arr, cmap="coolwarm", vmin=-vmax, vmax=vmax, interpolation="nearest")
            if row_idx == 0:
                ax.set_title(title)
            if col_idx == 0:
                ax.set_ylabel(cfg)
            ax.set_xticks([])
            ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_path = fig_dir / out_name
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_selected_trace_cov_channel_square_pdfs(fig_dir, trace_artifacts):
    if trace_artifacts is None:
        return []
    out_paths = []
    for cfg in ("raw", "DUP"):
        panel_specs = [
            (f"{cfg}_e_channel_cov", r"Cov($e$)", f"{cfg.lower()}_cov_e_square.pdf"),
            (f"{cfg}_rx_channel_cov", r"Cov($Rs$)", f"{cfg.lower()}_cov_rs_square.pdf"),
            (f"{cfg}_n_channel_cov", r"Cov($n$)", f"{cfg.lower()}_cov_n_square.pdf"),
        ]
        if any(key not in trace_artifacts.files for key, _, _ in panel_specs):
            continue
        for key, title, filename in panel_specs:
            arr = np.asarray(trace_artifacts[key], dtype=np.float64)
            vmax = max(float(np.max(np.abs(arr))), 1e-12)
            linthresh = max(vmax * 0.05, 1e-8)
            norm = mcolors.SymLogNorm(linthresh=linthresh, linscale=1.0, vmin=-vmax, vmax=vmax, base=10.0)
            fig, ax = plt.subplots(figsize=(PAPER_TOP_ROW_SQUARE_SIDE_IN, PAPER_TOP_ROW_SQUARE_SIDE_IN), dpi=300)
            im = ax.imshow(arr, cmap="coolwarm", norm=norm, interpolation="nearest")
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            fig.tight_layout()
            out_path = fig_dir / filename
            fig.savefig(out_path, format="pdf", bbox_inches="tight")
            plt.close(fig)
            out_paths.append(out_path)
    return out_paths


def _save_trace_cov_alignment_plot(fig_dir, cfg_names, trace_cov_alignment_rows, color_map):
    if not trace_cov_alignment_rows:
        return None
    label_order = ["e_cov", "rx_cov", "n_cov"]
    rows_by_pair = {(row["config"], row["label"]): row for row in trace_cov_alignment_rows}
    labels = [cfg for cfg in cfg_names if any((cfg, key) in rows_by_pair for key in label_order)]
    if not labels:
        return None

    fig, ax = plt.subplots(figsize=(8, 4), dpi=160)
    xs = np.arange(len(labels), dtype=np.float64)
    width = 0.24
    styles = [
        ("e_cov", -width, "Cov(e)", "tab:blue"),
        ("rx_cov", 0.0, "Cov(Rs)", "tab:orange"),
        ("n_cov", width, "Cov(n)", "tab:green"),
    ]
    for key, offset, legend_label, color in styles:
        vals = [
            float(rows_by_pair[(cfg, key)]["cosine"]) if (cfg, key) in rows_by_pair else np.nan
            for cfg in labels
        ]
        ax.bar(xs + offset, vals, width=width, label=legend_label, color=color, alpha=0.85)

    ax.set_xticks(xs, labels, rotation=20, ha="right")
    ax.set_ylabel("Cosine alignment with Q diag")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path = fig_dir / "trace_cov_alignment.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_otfs_plots(run_dir):
    data = load_otfs_run(run_dir)
    run_dir = data["run_dir"]
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in [
        "trace_cov_alignment.png",
        "trace_channel_energy_profiles.png",
        "trace_energy_fractions.png",
        "trace_gh_maps.png",
        "curve_summary_cubic_square.pdf",
        "raw_cov_e_square.pdf",
        "raw_cov_rs_square.pdf",
        "raw_cov_n_square.pdf",
        "dup_cov_e_square.pdf",
        "dup_cov_rs_square.pdf",
        "dup_cov_n_square.pdf",
        "trace_summary.png",
        "trace_scalar_align_compare.png",
        "trace_scalar_align_maps.png",
    ]:
        stale_path = fig_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    scatter_rows = data["scatter_rows"]
    summary_rows = data["summary_rows"]
    awgn_baseline_rows = data["awgn_baseline_rows"]
    trace_stats_rows = data["trace_stats_rows"]
    trace_cov_alignment_rows = data["trace_cov_alignment_rows"]
    trace_artifacts = data["trace_artifacts"]
    cfg_names = [row["config"] for row in summary_rows]
    palette = [
        "tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
        "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan",
    ]
    color_map = {name: palette[i % len(palette)] for i, name in enumerate(cfg_names)}
    color_map["DUP"] = "tab:cyan"

    fig, ax = plt.subplots(figsize=(10, 6))
    if awgn_baseline_rows:
        bx = [_to_float(row, "esnr_db") for row in awgn_baseline_rows]
        by = [_to_float(row, "psnr_mean_db") for row in awgn_baseline_rows]
        keep = [i for i, (x, y) in enumerate(zip(bx, by)) if np.isfinite(x) and np.isfinite(y)]
        if keep:
            bx = [bx[i] for i in keep]
            by = [by[i] for i in keep]
            ax.plot(bx, by, color="0.4", lw=1.2, alpha=0.95, label="AWGN baseline")
    for name in cfg_names:
        xs = []
        ys = []
        for row in scatter_rows:
            if row["config"] != name:
                continue
            x = _to_float(row, "esnr_db")
            y = _to_float(row, "psnr_db")
            if np.isfinite(x) and np.isfinite(y):
                xs.append(x)
                ys.append(y)
        if xs:
            ax.scatter(xs, ys, s=8, alpha=0.55, color=color_map[name], label=name)
    ax.set_xlabel("ESNR (dB)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("OTFS Scatter")
    _set_axes_from_awgn(ax, awgn_baseline_rows)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "scatter.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    _plot_awgn_cubic_baseline(ax, awgn_baseline_rows)
    cubic_cfg_names = [name for name in cfg_names if "Q" not in str(name)]
    for i, name in enumerate(cubic_cfg_names):
        xs = np.array([_to_float(row, "esnr_db") for row in scatter_rows if row["config"] == name], dtype=np.float64)
        ys = np.array([_to_float(row, "psnr_db") for row in scatter_rows if row["config"] == name], dtype=np.float64)
        keep = np.isfinite(xs) & np.isfinite(ys)
        xs = xs[keep]
        ys = ys[keep]
        if xs.size < 3:
            continue
        x_grid = np.linspace(np.min(xs), np.max(xs), 120, dtype=np.float64)
        y_mean, y_std = _fit_curve_bootstrap(xs, ys, x_grid, n_boot=300, seed=1000 + i)
        if y_mean is None:
            continue
        color = color_map[name]
        ax.scatter(xs, ys, s=10, alpha=0.18, color=color)
        ax.plot(x_grid, y_mean, color=color, lw=1.1, label=name)
        ax.fill_between(x_grid, y_mean - y_std, y_mean + y_std, color=color, alpha=0.12)
    ax.set_xlabel("ESNR (dB)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("OTFS LOWESS RD Curves")
    _set_axes_from_awgn(ax, awgn_baseline_rows)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "curve_summary.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    if awgn_baseline_rows:
        bx = np.array([_to_float(row, "esnr_db") for row in awgn_baseline_rows], dtype=np.float64)
        by = np.array([_to_float(row, "psnr_mean_db") for row in awgn_baseline_rows], dtype=np.float64)
        keep = np.isfinite(bx) & np.isfinite(by)
        bx = bx[keep]
        by = by[keep]
        if bx.size:
            ax.plot(bx, by, color="0.45", lw=1.2, alpha=0.9, label="AWGN baseline")
    for i, name in enumerate(cfg_names):
        xs = np.array([_to_float(row, "esnr_db") for row in scatter_rows if row["config"] == name], dtype=np.float64)
        ys = np.array([_to_float(row, "psnr_db") for row in scatter_rows if row["config"] == name], dtype=np.float64)
        keep = np.isfinite(xs) & np.isfinite(ys)
        xs = xs[keep]
        ys = ys[keep]
        if xs.size < 4:
            continue
        x_grid = np.linspace(np.min(xs), np.max(xs), 120, dtype=np.float64)
        y_mean, y_std = _fit_poly_bootstrap(xs, ys, x_grid, degree=3, n_boot=300, seed=2000 + i)
        if y_mean is None:
            continue
        color = color_map[name]
        ax.scatter(xs, ys, s=10, alpha=0.18, color=color)
        ax.plot(x_grid, y_mean, color=color, lw=1.1, label=name)
        ax.fill_between(x_grid, y_mean - y_std, y_mean + y_std, color=color, alpha=0.12)
    ax.set_xlabel("ESNR (dB)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("OTFS Cubic RD Curves")
    _set_axes_from_awgn(ax, awgn_baseline_rows)
    ax.set_xlim(9.0, 11.0)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "curve_summary_cubic.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    xs = np.arange(len(cfg_names))
    mean_psnr = [_to_float(row, "psnr_mean_db") for row in summary_rows]
    std_psnr = [_to_float(row, "psnr_std_db") for row in summary_rows]
    mean_esnr = [_to_float(row, "esnr_mean_db") for row in summary_rows]
    ax.errorbar(xs, mean_psnr, yerr=std_psnr, fmt="o", lw=1.1, capsize=4, color="tab:red")
    ax.set_xticks(xs, cfg_names, rotation=20, ha="right")
    ax.set_ylabel("PSNR (dB)", color="tab:red")
    ax.tick_params(axis="y", labelcolor="tab:red")
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(xs, mean_esnr, "s--", color="tab:blue", lw=1.0)
    ax2.set_ylabel("ESNR (dB)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax.set_title("OTFS Summary")
    fig.tight_layout()
    fig.savefig(fig_dir / "summary.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    trace_bar_path = None
    trace_square_pdf_path = None
    curve_summary_cubic_square_path = _save_curve_summary_cubic_square_pdf(
        fig_dir,
        scatter_rows,
        awgn_baseline_rows,
        cfg_names,
        color_map,
    )
    trace_gh_maps_path = _save_trace_gh_maps(fig_dir, trace_artifacts)
    trace_cov_maps_path = _save_trace_cov_maps(fig_dir, cfg_names, trace_artifacts, color_map)
    trace_channel_energy_path = None
    trace_energy_fraction_path = None
    trace_q_exact_decomp_path = _save_trace_q_exact_decomp(fig_dir, cfg_names, trace_artifacts, color_map)
    trace_fraction_compare_path = _save_trace_fraction_compare(fig_dir, cfg_names, trace_artifacts, color_map)
    trace_scalar_align_compare_path = None
    trace_scalar_align_maps_path = None
    trace_cov_channels_path = _save_trace_cov_matrix_grid(
        fig_dir,
        cfg_names,
        trace_artifacts,
        "trace_cov_channels.png",
        [
            ("q_channel_diag_matrix", r"$Q$ ch. diag"),
            ("e_channel_cov", r"Ch. 2nd moment $e$"),
            ("rx_channel_cov", r"Ch. 2nd moment $Rs$"),
            ("n_channel_cov", r"Ch. 2nd moment $n$"),
        ],
        row_scale=2.4,
        use_symlog=True,
    )
    raw_cov_square_paths = _save_selected_trace_cov_channel_square_pdfs(fig_dir, trace_artifacts)
    trace_cov_spatial_path = _save_trace_cov_matrix_grid(
        fig_dir,
        cfg_names,
        trace_artifacts,
        "trace_cov_spatial.png",
        [
            ("q_spatial_diag_matrix", r"$Q$ spatial diag"),
            ("e_spatial_cov", r"Spatial 2nd moment $e$"),
            ("rx_spatial_cov", r"Spatial 2nd moment $Rs$"),
            ("n_spatial_cov", r"Spatial 2nd moment $n$"),
        ],
        row_scale=2.5,
    )
    trace_cov_alignment_path = None
    if trace_stats_rows:
        matched_trace, _ = _matched_trace_arrays(
            scatter_rows,
            cfg_names,
            "trace_q_ce",
            target_esnr_db=TRACE_SUMMARY_TARGET_ESNR_DB,
            esnr_tol_db=TRACE_SUMMARY_ESNR_TOL_DB,
        )
        matched_mse, _ = _matched_trace_arrays(
            scatter_rows,
            cfg_names,
            "trace_decoder_mse",
            target_esnr_db=TRACE_SUMMARY_TARGET_ESNR_DB,
            esnr_tol_db=TRACE_SUMMARY_ESNR_TOL_DB,
        )
        labels = [cfg for cfg in cfg_names if cfg in matched_trace and matched_trace[cfg].size > 0]
        if labels:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
            xs = np.arange(len(labels))
            trace_mean = np.array([np.mean(matched_trace[label]) for label in labels], dtype=np.float64)
            trace_std = np.array([np.std(matched_trace[label]) for label in labels], dtype=np.float64)
            mse_mean = np.array([np.mean(matched_mse[label]) for label in labels], dtype=np.float64)
            mse_std = np.array([np.std(matched_mse[label]) for label in labels], dtype=np.float64)
            bar_colors = [color_map.get(label, palette[i % len(palette)]) for i, label in enumerate(labels)]

            axes[0].bar(xs, trace_mean, yerr=trace_std, capsize=4, color=bar_colors, alpha=0.85)
            axes[0].set_xticks(xs, labels, rotation=20, ha="right")
            axes[0].set_ylabel(r"Estimated $\mathrm{Tr}(Q C_e)$")
            axes[0].set_title(
                rf"Trace Comparison (Matched Trials, ESNR $\approx {TRACE_SUMMARY_TARGET_ESNR_DB:.1f}\pm{TRACE_SUMMARY_ESNR_TOL_DB:.1f}$ dB)"
            )
            axes[0].grid(True, axis="y", alpha=0.25)

            axes[1].bar(xs, mse_mean, yerr=mse_std, capsize=4, color=bar_colors, alpha=0.85)
            axes[1].set_xticks(xs, labels, rotation=20, ha="right")
            axes[1].set_ylabel("Decoder MSE")
            axes[1].set_title(
                rf"Trace-Path Decoder MSE (Matched Trials, ESNR $\approx {TRACE_SUMMARY_TARGET_ESNR_DB:.1f}\pm{TRACE_SUMMARY_ESNR_TOL_DB:.1f}$ dB)"
            )
            axes[1].grid(True, axis="y", alpha=0.25)

            fig.tight_layout()
            trace_bar_path = None
            plt.close(fig)

            trace_square_pdf_path = _save_trace_summary_square_pdf(
                fig_dir,
                labels,
                trace_mean,
                trace_std,
                mse_mean,
                mse_std,
                bar_colors,
            )

    out = {
        "scatter": str((fig_dir / "scatter.png").resolve()),
        "summary": str((fig_dir / "summary.png").resolve()),
        "curve_summary": str((fig_dir / "curve_summary.png").resolve()),
        "curve_summary_cubic": str((fig_dir / "curve_summary_cubic.png").resolve()),
    }
    if curve_summary_cubic_square_path is not None:
        out["curve_summary_cubic_square"] = str(curve_summary_cubic_square_path.resolve())
    if trace_bar_path is not None:
        out["trace_summary"] = str(trace_bar_path.resolve())
    if trace_square_pdf_path is not None:
        out["trace_summary_square_pdf"] = str(trace_square_pdf_path.resolve())
    if trace_gh_maps_path is not None:
        out["trace_gh_maps"] = str(trace_gh_maps_path.resolve())
    if trace_cov_maps_path is not None:
        out["trace_cov_maps"] = str(trace_cov_maps_path.resolve())
    if trace_channel_energy_path is not None:
        out["trace_channel_energy_profiles"] = str(trace_channel_energy_path.resolve())
    if trace_energy_fraction_path is not None:
        out["trace_energy_fractions"] = str(trace_energy_fraction_path.resolve())
    if trace_q_exact_decomp_path is not None:
        out["trace_q_exact_decomp"] = str(trace_q_exact_decomp_path.resolve())
    if trace_fraction_compare_path is not None:
        out["trace_fraction_compare"] = str(trace_fraction_compare_path.resolve())
    if trace_scalar_align_compare_path is not None:
        out["trace_scalar_align_compare"] = str(trace_scalar_align_compare_path.resolve())
    if trace_scalar_align_maps_path is not None:
        out["trace_scalar_align_maps"] = str(trace_scalar_align_maps_path.resolve())
    if trace_cov_channels_path is not None:
        out["trace_cov_channels"] = str(trace_cov_channels_path.resolve())
    for raw_cov_path in raw_cov_square_paths:
        out[raw_cov_path.stem] = str(raw_cov_path.resolve())
    if trace_cov_spatial_path is not None:
        out["trace_cov_spatial"] = str(trace_cov_spatial_path.resolve())
    if trace_cov_alignment_path is not None:
        out["trace_cov_alignment"] = str(trace_cov_alignment_path.resolve())
    return out
