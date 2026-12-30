"""Legacy JSAC synchronization impairments and frequency-shaped noise."""

from __future__ import annotations

import numpy as np


LEGACY_PHY_REQUIRED = {
    "timing_lag_samples",
    "trailing_samples",
    "cfo_hz",
    "phase_noise_wiener_std_rad",
    "fsn_alpha",
    "fsn_f0",
}


def validate_legacy_phy(config: dict | None) -> dict | None:
    """Validate and normalize the compact legacy-impairment configuration."""

    if config is None:
        return None
    missing = LEGACY_PHY_REQUIRED - set(config)
    if missing:
        raise ValueError(f"legacy_phy is missing settings: {sorted(missing)}")
    output = {
        "timing_lag_samples": int(config["timing_lag_samples"]),
        "trailing_samples": int(config["trailing_samples"]),
        "cfo_hz": float(config["cfo_hz"]),
        "phase_noise_wiener_std_rad": float(
            config["phase_noise_wiener_std_rad"]
        ),
        "fsn_alpha": float(config["fsn_alpha"]),
        "fsn_f0": float(config["fsn_f0"]),
    }
    if output["timing_lag_samples"] < 0 or output["trailing_samples"] < 0:
        raise ValueError("legacy timing/trailing sample counts must be non-negative")
    if output["phase_noise_wiener_std_rad"] < 0.0:
        raise ValueError("legacy Wiener phase-noise standard deviation must be non-negative")
    if output["fsn_f0"] <= 0.0:
        raise ValueError("legacy FSN f0 must be positive")
    return output


def apply_legacy_time_impairments(
    samples: np.ndarray,
    sample_rate_hz: float,
    rng: np.random.Generator,
    config: dict,
) -> np.ndarray:
    """Apply the legacy timing lag, common CFO, and common Wiener phase noise.

    ``samples`` are shaped ``[time, rx]``. The operation order and common phase
    process match ``Semantic_OTFS/otfs_transmission_test.py``.
    """

    values = np.asarray(samples, dtype=np.complex64)
    if values.ndim != 2:
        raise ValueError("time-domain MIMO samples must have shape [time, rx]")
    settings = validate_legacy_phy(config)
    lag = settings["timing_lag_samples"]
    trailing = settings["trailing_samples"]
    output = np.pad(values, ((lag, trailing), (0, 0))).astype(np.complex64)
    index = np.arange(output.shape[0], dtype=np.float64)

    cfo_hz = settings["cfo_hz"]
    if abs(cfo_hz) > 0.0:
        cfo = np.exp(
            1j * 2.0 * np.pi * cfo_hz * index / float(sample_rate_hz)
        ).astype(np.complex64)
        output *= cfo[:, None]

    phase_std = settings["phase_noise_wiener_std_rad"]
    if phase_std > 0.0:
        increments = rng.normal(0.0, phase_std, size=output.shape[0])
        phase = np.exp(1j * np.cumsum(increments)).astype(np.complex64)
        output *= phase[:, None]
    return output


def frequency_selective_profile(alpha: float, f0: float, subcarriers: int) -> np.ndarray:
    """Return the mean-one legacy ``1/(|k|+f0)^alpha`` noise profile."""

    subcarriers = int(subcarriers)
    if subcarriers <= 0 or subcarriers % 2:
        raise ValueError("the legacy FSN profile requires a positive even subcarrier count")
    half = subcarriers // 2
    indices = np.concatenate((np.arange(-half, 0), np.arange(1, half + 1)))
    profile = np.power(np.abs(indices).astype(np.float64) + float(f0), -float(alpha))
    profile /= np.mean(profile)
    return profile


def add_frequency_selective_noise(
    received_grid: np.ndarray,
    transmitted_grid: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    alpha: float,
    f0: float,
) -> np.ndarray:
    """Add legacy FSN after demodulation and before channel estimation."""

    received = np.asarray(received_grid, dtype=np.complex64)
    transmitted = np.asarray(transmitted_grid, dtype=np.complex64)
    if received.shape != transmitted.shape:
        raise ValueError(
            f"received/transmitted resource-grid shapes differ: "
            f"{received.shape} != {transmitted.shape}"
        )
    active = np.abs(transmitted) > 0
    if not np.any(active):
        raise ValueError("the transmitted resource grid has no active elements")
    active_power = float(np.mean(np.abs(received[active]) ** 2))
    mean_variance = active_power / (10.0 ** (float(snr_db) / 10.0))
    profile = frequency_selective_profile(alpha, f0, received.shape[-1])
    variance = mean_variance * profile
    noise = (
        rng.normal(size=received.shape) + 1j * rng.normal(size=received.shape)
    ).astype(np.complex64)
    noise *= np.sqrt(variance / 2.0).astype(np.float32).reshape(
        *((1,) * (received.ndim - 1)), received.shape[-1]
    )
    return (received + noise).astype(np.complex64)
