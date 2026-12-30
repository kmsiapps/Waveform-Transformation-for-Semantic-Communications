"""Artifact-only Hessian plotting."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from semantic_otfs.plotting.hessian_core import save_hessian_plots


def plot_hessian_run(run_dir: str | Path):
    return save_hessian_plots(Path(run_dir))


def _save_heatmap(path: Path, array, title: str, cmap: str):
    fig, ax = plt.subplots(figsize=(5, 4), dpi=180)
    image = ax.imshow(array, cmap=cmap)
    ax.set_title(title)
    ax.set_xlabel("W")
    ax.set_ylabel("H")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _save_histogram(path: Path, values, title: str, xlabel: str):
    fig, ax = plt.subplots(figsize=(5, 4), dpi=180)
    ax.hist(values, bins=40)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_hessian_cv_run(run_dir: str | Path):
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    artifacts = np.load(run_dir / "artifacts.npz")
    figures = run_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    target_h = int(summary["target_h"])
    target_w = int(summary["target_w"])
    cv_map = artifacts["cv_percent_map"]
    center_mask = np.ones(cv_map.shape, dtype=bool)
    center_mask[target_h, target_w] = False

    outputs = {
        "mean_hessian_map": figures / "mean_hessian_map.png",
        "std_hessian_map": figures / "std_hessian_map.png",
        "cv_percent_map": figures / "cv_percent_map.png",
        "cv_percent_hist": figures / "cv_percent_hist.png",
    }
    _save_heatmap(
        outputs["mean_hessian_map"],
        artifacts["mean_hessian_map"],
        f"Mean Abs Loss Hessian @ ({target_h}, {target_w})",
        "magma",
    )
    _save_heatmap(
        outputs["std_hessian_map"],
        artifacts["std_hessian_map"],
        f"Std Abs Loss Hessian @ ({target_h}, {target_w})",
        "cividis",
    )
    _save_heatmap(
        outputs["cv_percent_map"],
        cv_map,
        f"Entry-wise CV (%) @ ({target_h}, {target_w})",
        "viridis",
    )
    _save_histogram(
        outputs["cv_percent_hist"],
        cv_map[center_mask].reshape(-1),
        "Entry-wise CV Histogram (off-center)",
        "CV (%)",
    )
    return {key: str(path.resolve()) for key, path in outputs.items()}
