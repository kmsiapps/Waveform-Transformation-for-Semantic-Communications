"""Render the quantitative panels in both papers from the bundled statistics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import sys
import shutil

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import aggregate_magazine_ota as ota
from semantic_otfs.plotting import hessian_core, paper
from semantic_otfs.studies import jsac_analysis as analysis, jsac_diagnostics as diag

DATA = ROOT / "paper_data"
J = DATA / "jsac"
W = DATA / "wcm"
OUT = ROOT / "results" / "paper"
STYLE = {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42}


def verify_inputs():
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected data in {name}. Restore the original file.")


def save(fig, name):
    fig.savefig(OUT / "jsac" / (name + ".pdf"))
    plt.close(fig)


def jsac_curves():
    for tag, snr, eq in (("zf0", 0, "ZF"), ("mmse10", 10, "MMSE"), ("ota", 10, "USRP")):
        points = pd.read_csv(J / ("points_" + tag + (".csv" if tag == "ota" else ".csv.gz")))
        curves = pd.read_csv(J / f"psnr_{tag}.csv")
        awgn = pd.read_csv(J / f"awgn_{tag}.csv")
        settings = {"model_snr_db": snr, "curve_minimum_effective_samples": 80}
        if tag == "ota":
            settings.update(curve_minimum_effective_samples=1, curve_scatter_size=7, curve_scatter_alpha=0.18)
            grid = np.linspace(9, 11, 121)
            coefficients = np.polyfit(awgn.esnr_db, awgn.psnr_mean_db, 3)
            awgn = pd.DataFrame(dict(esnr_db=grid, estimate=np.polyval(coefficients, grid),
                                     effective_samples=len(awgn)))
        analysis._save_single_curve_figure(
            points, curves, awgn, settings, eq, "psnr", "PSNR (dB)", OUT / "jsac"
        )


def jsac_diagnostics():
    with np.load(J / "uma_moments.npz", allow_pickle=False) as archive:
        moments = {name: {k[len(name)+1:]: archive[k] for k in archive if k.startswith(name + "_")}
                   for name in ("raw", "DUP")}
    with TemporaryDirectory() as temp:
        path = diag._save_covariance_comparison(Path(temp), moments, 10, "UMa")
        shutil.copyfile(path, OUT / "jsac" / path.name)
    trace = pd.read_csv(J / "trace_summary.csv")
    diag._save_trace_panel(
        OUT / "jsac", 10, tuple(trace.waveform), trace.trace_q_error_mean.to_numpy(),
        trace.decoder_mse_mean.to_numpy(), [trace.linear_slope[0], trace.linear_intercept[0]],
        trace.linear_r_squared[0],
    )
    hessian_core._save_hessian_square_pdf(
        OUT / "jsac" / "Hessian_Q_Vulnerability_10dB.pdf", np.loadtxt(J / "hessian.csv", delimiter=",")
    )
    profiles = pd.read_csv(J / "q_profiles.csv")
    fig, ax = plt.subplots(figsize=(2.3, 2.3))
    fig.subplots_adjust(left=.22, right=.96, bottom=.20, top=.96)
    ax.set_box_aspect(1)
    x = profiles.channel_index
    ax.plot(x, profiles.q_vulnerability, color="tab:red", lw=1.8, label="Hessian")
    ax.plot(x, profiles.symbol_covariance, color="tab:blue", lw=2.1,
            linestyle=(0, (1, 1.1)), label="Input 2nd-order stats.")
    ax.plot(x, profiles.permuted_symbol_covariance, "-.o", color="tab:green", lw=1.7,
            markersize=2.2, markevery=12, label="Permuted 2nd-order stats.")
    ax.set(xlabel="Channel index", ylabel="Normalized magnitude")
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=7)
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    save(fig, "Symbol_Covariance_vs_Q_10dB")

    hist = pd.read_csv(J / "error_histograms.csv")
    fig, ax = plt.subplots(figsize=(3.45, 2.7), dpi=300)
    for wave in ("raw", "DFT-S-OFDM", "DUP"):
        part = hist[hist.waveform == wave]
        ax.plot(part.center, part.density, lw=1.5, color=diag.PLOT_COLORS[wave],
                label=diag.PLOT_LABELS.get(wave, wave))
    x = hist[hist.waveform == "raw"].center.to_numpy()
    ax.plot(x, np.exp(-.5*x*x)/np.sqrt(2*np.pi), "--", color="black", lw=1.3, label="Normal")
    ax.set(xlim=(-3, 3), xlabel="Per-realization standardized error", ylabel="Density",
           title="Empirical Error Distribution")
    ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "Error_Distribution_10dB")

    with plt.rc_context(STYLE):
        df = pd.read_csv(J / "locality.csv")
        fig, ax = plt.subplots(figsize=(2.3, 2.3))
        for key, label, marker in (("cnn", "ImageNet-trained CNN", "o"), ("vit", "CIFAR-10-trained ViT", "s")):
            part = df[(df.model == key) & (df.matrix == "exact")]
            x = part.normalized_radius.to_numpy()
            ax.plot(x, part["mean"], marker=marker, markersize=3.5, lw=1.5, label=label)
            ax.fill_between(x, part.ci_low.to_numpy(), part.ci_high.to_numpy(), alpha=.15)
        ax.set(xlabel=r"Normalized radius $r/L$", ylabel="Off-diagonal energy fraction",
               ylim=(0, 1.025), xlim=(0, 1))
        ax.grid(alpha=.2)
        ax.legend(loc="lower right", fontsize=6)
        fig.subplots_adjust(left=.30, right=.98, bottom=.2, top=.98)
        ax.set_box_aspect(1)
        ax.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.tick_params(labelsize=7)
        save(fig, "locality_models")

        df = pd.read_csv(J / "dither_conditioning.csv")
        fig, ax = plt.subplots(figsize=(3.45, 2.65))
        for mode, color in (("MMSE", "tab:blue"), ("ZF", "tab:orange")):
            for snr, style in ((10, "-o"), (20, "--s")):
                group = df[(df.equalizer == mode) & (df.snr_db == snr)].sort_values("kappa")
                ax.plot(group.kappa, group.delta_psnr, style, color=color, markersize=4,
                        lw=1.3, label=f"{mode}, {snr} dB")
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
        ax.set(xlabel=r"Channel condition number $\kappa$", ylabel="DUP–UP PSNR gain (dB)")
        ax.axhline(0, color=".6", lw=.6)
        ax.grid(alpha=.2)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        fig.tight_layout(pad=.6)
        save(fig, "dither_conditioning")


def wcm_figures():
    folder = OUT / "wcm"
    with TemporaryDirectory() as temp:
        for source, plot, name in (
            ("symbol-distribution", paper.plot_magazine_symbol_distribution_run, "symbol_distributions"),
            ("papr", paper.plot_magazine_papr_run, "papr_ccdf"),
            ("waveform-distribution", paper.plot_magazine_time_distribution_run, "waveform_distributions"),
        ):
            kwargs = {"compact": True} if source != "waveform-distribution" else {}
            paths = plot(W / source, output_dir=temp, figure_size=ota.PAPER_CURVE_SIZE_IN, **kwargs)
            shutil.copyfile(paths["pdf"], folder / (name + ".pdf"))
    points = pd.read_csv(W / "points.csv.gz")
    source = ROOT / "configs/ota/awgn_baseline_combined_analogdeepcmc_pack9.csv"
    for metric, name in (("psnr", "psnr_usrp_curve"), ("nmse", "nmse_csi_curve")):
        curves = pd.read_csv(W / f"{metric}.csv")
        grid = np.linspace(9, 11, 121)
        baseline = ota._awgn_curve(source, metric, grid)
        ota._save_figure(points, curves, baseline, metric, grid, folder / (name + ".pdf"), layout="half")


if __name__ == "__main__":
    verify_inputs()
    for folder in ("jsac", "wcm"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    jsac_curves()
    jsac_diagnostics()
    wcm_figures()
    print(f"Saved 10 JSAC and 5 WCM panels in {OUT}")

