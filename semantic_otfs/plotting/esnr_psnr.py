"""Compact ESNR--PSNR figures with binned 95% confidence intervals."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "raw": "#1f77b4",
    "D": "#ff7f0e",
    "P": "#9467bd",
    "U": "#2ca02c",
    "UP": "#d62728",
    "DUP": "#8c564b",
    "AWGN": "#555555",
}


def _load_pairs(metrics_csv: Path):
    values = defaultdict(dict)
    with metrics_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["condition_id"], int(row["trial_id"]))
            values[key][row["metric_name"]] = float(row["value"])
    output = defaultdict(list)
    for (condition, _), metrics in values.items():
        if "esnr" in metrics and "psnr" in metrics:
            output[condition].append((metrics["esnr"], metrics["psnr"]))
    return output


def _binned_interval(points, x_limits, bins=20):
    points = np.asarray(points, dtype=np.float64)
    edges = np.linspace(x_limits[0], x_limits[1], bins + 1)
    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (points[:, 0] >= left) & (points[:, 0] < right)
        selected = points[mask]
        if selected.shape[0] < 3:
            continue
        mean = float(np.mean(selected[:, 1]))
        ci = 1.96 * float(np.std(selected[:, 1], ddof=1)) / np.sqrt(selected.shape[0])
        rows.append((float(np.mean(selected[:, 0])), mean, ci, int(selected.shape[0])))
    return rows


def plot_esnr_psnr(run_dir: str | Path, channels, model_snr_db: int):
    run_dir = Path(run_dir)
    pairs = _load_pairs(run_dir / "metrics.csv")
    figure_dir = run_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    x_limits = (-2.0, 2.0) if int(model_snr_db) == 0 else (9.0, 11.0)
    outputs = []
    for channel in channels:
        fig, axis = plt.subplots(figsize=(3.45, 3.45), dpi=240)
        curve_rows = []
        names = ["AWGN"] + [
            condition.split("/", 1)[1]
            for condition in pairs
            if condition.startswith(f"{channel}/")
        ]
        for name in dict.fromkeys(names):
            condition = "AWGN/AWGN" if name == "AWGN" else f"{channel}/{name}"
            if condition not in pairs:
                continue
            curve = _binned_interval(pairs[condition], x_limits)
            if not curve:
                continue
            x, mean, ci, count = map(np.asarray, zip(*curve))
            style = "--" if name == "AWGN" else "-"
            axis.plot(x, mean, style, lw=1.35, color=COLORS[name], label=name)
            axis.fill_between(x, mean - ci, mean + ci, color=COLORS[name], alpha=0.14)
            curve_rows.extend(
                {
                    "condition": condition,
                    "esnr_db": float(x_value),
                    "psnr_mean_db": float(mean_value),
                    "ci95_db": float(ci_value),
                    "count": int(count_value),
                }
                for x_value, mean_value, ci_value, count_value in zip(
                    x, mean, ci, count, strict=True
                )
            )
        axis.set_xlim(*x_limits)
        axis.set_xlabel("ESNR (dB)")
        axis.set_ylabel("PSNR (dB)")
        axis.grid(True, alpha=0.25)
        axis.legend(frameon=False, fontsize=7, ncol=2)
        fig.tight_layout()
        stem = f"{channel}_model_snr_{int(model_snr_db)}dB_esnr_psnr_zoom"
        png = figure_dir / f"{stem}.png"
        pdf = figure_dir / f"{stem}.pdf"
        source = figure_dir / f"{stem}.csv"
        fig.savefig(png)
        fig.savefig(pdf)
        plt.close(fig)
        with source.open("w", newline="", encoding="utf-8") as handle:
            fields = ["condition", "esnr_db", "psnr_mean_db", "ci95_db", "count"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(curve_rows)
        outputs.extend([png, pdf, source])
    return outputs

