"""Distribution and repeated-trial statistics shared by analyses."""

from __future__ import annotations

import numpy as np


def excess_kurtosis(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    centered = values - np.mean(values)
    variance = float(np.mean(centered**2))
    if variance <= 1e-12:
        return float("nan")
    return float(np.mean(centered**4) / variance**2 - 3.0)


def gaussianity_test(values: np.ndarray) -> dict[str, float]:
    """D'Agostino--Pearson normality test plus excess kurtosis."""

    from scipy.stats import normaltest

    values = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    if finite.size < 8:
        raise ValueError("gaussianity_test requires at least eight finite samples")
    statistic, p_value = normaltest(finite)
    return {
        "samples": int(finite.size),
        "statistic": float(statistic),
        "p_value": float(p_value),
        "excess_kurtosis": excess_kurtosis(finite),
    }


def mean_confidence_interval(values: np.ndarray) -> tuple[float, float]:
    """Return the sample mean and normal-approximation 95% half-width."""

    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise ValueError("confidence interval requires at least two finite samples")
    return (
        float(np.mean(values)),
        1.96 * float(np.std(values, ddof=1)) / np.sqrt(values.size),
    )


def local_linear_predict(
    x: np.ndarray,
    y: np.ndarray,
    x_grid: np.ndarray,
    bandwidth: float,
    multiplicity: np.ndarray | None = None,
) -> np.ndarray:
    """Tricube local-linear conditional-mean estimate on a fixed bandwidth."""

    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    x_grid = np.asarray(x_grid, dtype=np.float64).reshape(-1)
    if x.size != y.size or x.size < 3:
        raise ValueError("local-linear fitting requires at least three x/y pairs")
    if float(bandwidth) <= 0.0:
        raise ValueError("bandwidth must be positive")
    counts = (
        np.ones(x.size, dtype=np.float64)
        if multiplicity is None
        else np.asarray(multiplicity, dtype=np.float64).reshape(-1)
    )
    if counts.size != x.size or np.any(counts < 0.0):
        raise ValueError("multiplicity must be nonnegative and match x")

    centered = x[:, None] - x_grid[None, :]
    distance = np.abs(centered) / float(bandwidth)
    weight = np.where(
        distance < 1.0, (1.0 - np.minimum(distance, 1.0) ** 3) ** 3, 0.0
    )
    weight *= counts[:, None]
    s0 = np.sum(weight, axis=0)
    s1 = np.sum(weight * centered, axis=0)
    s2 = np.sum(weight * centered**2, axis=0)
    t0 = np.sum(weight * y[:, None], axis=0)
    t1 = np.sum(weight * y[:, None] * centered, axis=0)
    determinant = s0 * s2 - s1**2
    output = np.full(x_grid.size, np.nan, dtype=np.float64)
    valid = (s0 > 1e-12) & (np.abs(determinant) > 1e-12)
    output[valid] = (
        t0[valid] * s2[valid] - t1[valid] * s1[valid]
    ) / determinant[valid]
    return output


def bootstrap_local_linear_contrasts(
    arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    x_grid: np.ndarray,
    bandwidth: float,
    *,
    reference: str = "raw",
    repetitions: int = 2000,
    seed: int = 20260820,
    device: str = "auto",
    minimum_effective_samples: float = 40.0,
    contrasts: tuple[tuple[str, str], ...] | None = None,
    cluster_ids: np.ndarray | tuple[np.ndarray, ...] | None = None,
    nested_cluster_ids: tuple[np.ndarray, np.ndarray] | None = None,
    stratified_cluster_ids: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """GPU-vectorized paired bootstrap of fixed-bandwidth method contrasts.

    Every mapping value is ``(x, y)`` ordered by the same global trial IDs.
    One bootstrap multiplicity matrix is shared by all methods, preserving the
    trial-level channel/noise pairing. Returned confidence intervals concern
    conditional mean PSNR contrasts, not individual-trial prediction intervals.
    """

    if reference not in arrays:
        raise KeyError(f"reference method is missing: {reference}")
    if int(repetitions) < 100:
        raise ValueError("at least 100 bootstrap repetitions are required")
    methods = tuple(arrays)
    comparison_methods = tuple(value for value in methods if value != reference)
    contrast_pairs = (
        tuple((value, reference) for value in comparison_methods)
        if contrasts is None
        else tuple((str(left), str(right)) for left, right in contrasts)
    )
    if not contrast_pairs:
        raise ValueError("at least one waveform contrast is required")
    missing_contrast_methods = {
        value for pair in contrast_pairs for value in pair if value not in arrays
    }
    if missing_contrast_methods:
        raise KeyError(f"contrast methods are missing: {sorted(missing_contrast_methods)}")
    x_grid = np.asarray(x_grid, dtype=np.float64).reshape(-1)
    if x_grid.size < 1 or not np.all(np.isfinite(x_grid)):
        raise ValueError("x_grid must contain finite values")
    if float(bandwidth) <= 0.0:
        raise ValueError("bandwidth must be positive")

    prepared = {}
    trial_count = None
    for method, (x, y) in arrays.items():
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if x.size != y.size or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError(f"{method}: x/y must be paired finite arrays")
        if trial_count is None:
            trial_count = x.size
        elif x.size != trial_count:
            raise ValueError("all methods must contain the same global trial IDs")
        prepared[method] = (x, y)
    if trial_count is None or trial_count < 3:
        raise ValueError("at least three paired global trials are required")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("vectorized contrast bootstrap requires PyTorch") from exc
    requested = str(device).lower()
    if requested in {"auto", "cuda"}:
        selected = "cuda" if torch.cuda.is_available() else "cpu"
    elif requested == "numpy":
        selected = "cpu"
    else:
        selected = str(device)
    if selected.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable: {device}")
    torch_device = torch.device(selected)
    dtype = torch.float64

    rng = np.random.default_rng(int(seed))
    counts = None
    modes = sum(
        value is not None
        for value in (cluster_ids, nested_cluster_ids, stratified_cluster_ids)
    )
    if modes > 1:
        raise ValueError(
            "use only one of cluster_ids, nested_cluster_ids, or stratified_cluster_ids"
        )
    if stratified_cluster_ids is not None:
        stratum_values = np.asarray(stratified_cluster_ids[0]).reshape(-1)
        child_values = np.asarray(stratified_cluster_ids[1]).reshape(-1)
        if stratum_values.size != trial_count or child_values.size != trial_count:
            raise ValueError("stratified cluster IDs must match the paired trials")
        _, stratum_inverse = np.unique(
            stratum_values.astype(str), return_inverse=True
        )
        stratum_count = int(np.max(stratum_inverse)) + 1
        counts = torch.zeros(
            (int(repetitions), trial_count), dtype=dtype, device=torch_device
        )
        for stratum_index in range(stratum_count):
            row_indices = np.flatnonzero(stratum_inverse == stratum_index)
            _, child_inverse = np.unique(
                child_values[row_indices].astype(str), return_inverse=True
            )
            child_count = int(np.max(child_inverse)) + 1
            if child_count < 2:
                raise ValueError(
                    "stratified bootstrap requires at least two children per stratum"
                )
            sampled = rng.integers(
                0,
                child_count,
                size=(int(repetitions), child_count),
                dtype=np.int64,
            )
            sampled = torch.as_tensor(sampled, device=torch_device)
            child_counts = torch.zeros(
                (int(repetitions), child_count), dtype=dtype, device=torch_device
            )
            child_counts.scatter_add_(
                1, sampled, torch.ones_like(sampled, dtype=dtype)
            )
            counts[:, torch.as_tensor(row_indices, device=torch_device)] = (
                child_counts[
                    :, torch.as_tensor(child_inverse, device=torch_device)
                ]
            )
        cluster_dimensions = None
    elif nested_cluster_ids is not None:
        parent_values = np.asarray(nested_cluster_ids[0]).reshape(-1)
        child_values = np.asarray(nested_cluster_ids[1]).reshape(-1)
        if parent_values.size != trial_count or child_values.size != trial_count:
            raise ValueError("nested cluster IDs must match the paired trials")
        _, parent_inverse = np.unique(
            parent_values.astype(str), return_inverse=True
        )
        parent_count = int(np.max(parent_inverse)) + 1
        if parent_count < 2:
            raise ValueError("nested bootstrap requires at least two parents")
        parent_sampled = rng.integers(
            0,
            parent_count,
            size=(int(repetitions), parent_count),
            dtype=np.int64,
        )
        parent_sampled = torch.as_tensor(parent_sampled, device=torch_device)
        parent_counts = torch.zeros(
            (int(repetitions), parent_count), dtype=dtype, device=torch_device
        )
        parent_counts.scatter_add_(
            1,
            parent_sampled,
            torch.ones_like(parent_sampled, dtype=dtype),
        )
        counts = torch.zeros(
            (int(repetitions), trial_count), dtype=dtype, device=torch_device
        )
        for parent_index in range(parent_count):
            row_indices = np.flatnonzero(parent_inverse == parent_index)
            _, child_inverse = np.unique(
                child_values[row_indices].astype(str), return_inverse=True
            )
            child_count = int(np.max(child_inverse)) + 1
            sampled = rng.integers(
                0,
                child_count,
                size=(int(repetitions), child_count),
                dtype=np.int64,
            )
            sampled = torch.as_tensor(sampled, device=torch_device)
            child_counts = torch.zeros(
                (int(repetitions), child_count), dtype=dtype, device=torch_device
            )
            child_counts.scatter_add_(
                1, sampled, torch.ones_like(sampled, dtype=dtype)
            )
            row_indices_tensor = torch.as_tensor(row_indices, device=torch_device)
            counts[:, row_indices_tensor] = (
                parent_counts[:, parent_index, None]
                * child_counts[
                    :, torch.as_tensor(child_inverse, device=torch_device)
                ]
            )
        del parent_sampled, parent_counts
        cluster_dimensions = None
    elif cluster_ids is None:
        cluster_dimensions = ()
    elif isinstance(cluster_ids, tuple):
        cluster_dimensions = cluster_ids
    else:
        cluster_dimensions = (cluster_ids,)
    if cluster_dimensions is not None and not cluster_dimensions:
        cluster_dimensions = (np.arange(trial_count),)

    for dimension in cluster_dimensions or ():
        values = np.asarray(dimension).reshape(-1)
        if values.size != trial_count:
            raise ValueError("every cluster_ids dimension must match the paired trials")
        _, row_clusters = np.unique(values.astype(str), return_inverse=True)
        unit_count = int(np.max(row_clusters)) + 1
        if unit_count < 2:
            raise ValueError("cluster bootstrap requires at least two clusters per dimension")
        sampled_ids = rng.integers(
            0,
            unit_count,
            size=(int(repetitions), unit_count),
            dtype=np.int64,
        )
        sampled_ids = torch.as_tensor(sampled_ids, device=torch_device)
        unit_counts = torch.zeros(
            (int(repetitions), unit_count), dtype=dtype, device=torch_device
        )
        unit_counts.scatter_add_(
            1, sampled_ids, torch.ones_like(sampled_ids, dtype=dtype)
        )
        row_counts = unit_counts[
            :, torch.as_tensor(row_clusters, device=torch_device)
        ]
        counts = row_counts if counts is None else counts * row_counts
        del sampled_ids, unit_counts, row_counts

    grid = torch.as_tensor(x_grid, dtype=dtype, device=torch_device)
    predictions = {}
    point_predictions = {}
    effective_samples = {}
    finite_rates = {}
    for method in methods:
        x_np, y_np = prepared[method]
        x = torch.as_tensor(x_np, dtype=dtype, device=torch_device)
        y = torch.as_tensor(y_np, dtype=dtype, device=torch_device)
        centered = x[:, None] - grid[None, :]
        distance = torch.abs(centered) / float(bandwidth)
        weight = torch.where(
            distance < 1.0,
            (1.0 - torch.clamp(distance, max=1.0) ** 3) ** 3,
            torch.zeros_like(distance),
        )
        features = torch.stack(
            (
                weight,
                weight * centered,
                weight * centered**2,
                weight * y[:, None],
                weight * y[:, None] * centered,
            ),
            dim=-1,
        )
        summary = counts @ features.reshape(trial_count, -1)
        summary = summary.reshape(int(repetitions), x_grid.size, 5)
        s0, s1, s2, t0, t1 = summary.unbind(dim=-1)
        determinant = s0 * s2 - s1**2
        estimate = (t0 * s2 - t1 * s1) / determinant
        valid = (s0 > 1e-12) & (torch.abs(determinant) > 1e-12)
        estimate = torch.where(valid, estimate, torch.nan)
        predictions[method] = estimate
        finite_rates[method] = torch.mean(valid.to(dtype), dim=0)

        point = torch.sum(features, dim=0)
        ps0, ps1, ps2, pt0, pt1 = point.unbind(dim=-1)
        pdet = ps0 * ps2 - ps1**2
        point_estimate = (pt0 * ps2 - pt1 * ps1) / pdet
        point_valid = (ps0 > 1e-12) & (torch.abs(pdet) > 1e-12)
        point_predictions[method] = torch.where(
            point_valid, point_estimate, torch.nan
        )
        effective_samples[method] = ps0**2 / torch.sum(weight**2, dim=0).clamp_min(1e-12)

    contrast_bootstrap = torch.stack(
        [predictions[left] - predictions[right] for left, right in contrast_pairs],
        dim=1,
    )
    contrast_point = torch.stack(
        [point_predictions[left] - point_predictions[right] for left, right in contrast_pairs],
        dim=0,
    )
    prediction_lower = {
        method: torch.nanquantile(predictions[method], 0.025, dim=0)
        for method in methods
    }
    prediction_upper = {
        method: torch.nanquantile(predictions[method], 0.975, dim=0)
        for method in methods
    }
    pointwise_lower = torch.nanquantile(contrast_bootstrap, 0.025, dim=0)
    pointwise_upper = torch.nanquantile(contrast_bootstrap, 0.975, dim=0)
    finite_contrast = torch.isfinite(contrast_bootstrap)
    finite_count = torch.sum(finite_contrast, dim=0).clamp_min(2)
    bootstrap_mean = torch.nanmean(contrast_bootstrap, dim=0)
    centered_bootstrap = torch.where(
        finite_contrast,
        contrast_bootstrap - bootstrap_mean[None, ...],
        torch.zeros_like(contrast_bootstrap),
    )
    standard_error = torch.sqrt(
        torch.sum(centered_bootstrap**2, dim=0) / (finite_count - 1)
    )

    effective = torch.stack([effective_samples[method] for method in methods])
    finite = torch.stack([finite_rates[method] for method in methods])
    valid_grid = (
        torch.all(effective >= float(minimum_effective_samples), dim=0)
        & torch.all(finite >= 0.95, dim=0)
        & torch.all(torch.isfinite(contrast_point), dim=0)
    )
    if not bool(torch.any(valid_grid)):
        raise RuntimeError(
            "no x-grid location has enough common-support effective samples"
        )

    scale = standard_error.clamp_min(1e-12)
    standardized = torch.abs(
        (contrast_bootstrap - contrast_point[None, ...]) / scale[None, ...]
    )
    standardized = standardized[..., valid_grid]
    # A grid point may pass the 95% finite-rate rule while a small number of
    # bootstrap replicates are singular. Those missing fits carry no evidence
    # for the max-t statistic and must not poison the replicate-wise maximum.
    standardized = torch.nan_to_num(standardized, nan=0.0)
    maximum_t = torch.amax(standardized, dim=(1, 2))
    simultaneous_critical_value = torch.quantile(maximum_t, 0.95)
    simultaneous_lower = contrast_point - simultaneous_critical_value * scale
    simultaneous_upper = contrast_point + simultaneous_critical_value * scale

    interval_bootstrap = torch.nanmean(
        contrast_bootstrap[..., valid_grid], dim=-1
    )
    interval_point = torch.mean(contrast_point[..., valid_grid], dim=-1)
    interval_lower = torch.quantile(interval_bootstrap, 0.025, dim=0)
    interval_upper = torch.quantile(interval_bootstrap, 0.975, dim=0)

    def cpu(value):
        return value.detach().cpu().numpy()

    return {
        "methods": methods,
        "reference": reference,
        "comparison_methods": comparison_methods,
        "contrast_pairs": contrast_pairs,
        "contrast_names": tuple(f"{left}-{right}" for left, right in contrast_pairs),
        "x_grid": x_grid,
        "bandwidth": float(bandwidth),
        "repetitions": int(repetitions),
        "seed": int(seed),
        "device": str(torch_device),
        "minimum_effective_samples": float(minimum_effective_samples),
        "point_predictions": {
            method: cpu(point_predictions[method]) for method in methods
        },
        "prediction_lower": {
            method: cpu(prediction_lower[method]) for method in methods
        },
        "prediction_upper": {
            method: cpu(prediction_upper[method]) for method in methods
        },
        "effective_samples": {
            method: cpu(effective_samples[method]) for method in methods
        },
        "valid_grid": cpu(valid_grid),
        "contrast": cpu(contrast_point),
        "pointwise_lower": cpu(pointwise_lower),
        "pointwise_upper": cpu(pointwise_upper),
        "simultaneous_lower": cpu(simultaneous_lower),
        "simultaneous_upper": cpu(simultaneous_upper),
        "simultaneous_critical_value": float(
            simultaneous_critical_value.detach().cpu()
        ),
        "interval_average": cpu(interval_point),
        "interval_average_lower": cpu(interval_lower),
        "interval_average_upper": cpu(interval_upper),
    }
