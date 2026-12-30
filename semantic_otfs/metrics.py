"""Small metric functions shared by tasks and analyses."""

from __future__ import annotations

import numpy as np


def _image_float(image) -> np.ndarray:
    array = np.asarray(image)
    if np.issubdtype(array.dtype, np.integer):
        return array.astype(np.float32) / float(np.iinfo(array.dtype).max)
    return np.clip(array.astype(np.float32), 0.0, 1.0)


def compute_psnr(reference, estimate) -> float:
    reference_f = _image_float(reference)
    estimate_f = _image_float(estimate)
    if reference_f.shape != estimate_f.shape:
        raise ValueError(f"PSNR shape mismatch: {reference_f.shape} != {estimate_f.shape}")
    mse = float(np.mean((reference_f - estimate_f) ** 2))
    return float("inf") if mse <= 1e-12 else float(10.0 * np.log10(1.0 / mse))


def compute_ssim(reference, estimate) -> float:
    try:
        from skimage.metrics import structural_similarity
    except ImportError as exc:
        raise RuntimeError("SSIM requires scikit-image") from exc
    reference_f = _image_float(reference)
    estimate_f = _image_float(estimate)
    return float(structural_similarity(reference_f, estimate_f, channel_axis=-1, data_range=1.0))


def compute_esnr(reference, estimate) -> float:
    reference = np.asarray(reference)
    estimate = np.asarray(estimate)
    if reference.shape != estimate.shape:
        raise ValueError(f"ESNR shape mismatch: {reference.shape} != {estimate.shape}")
    signal = float(np.mean(np.abs(reference) ** 2))
    error = float(np.mean(np.abs(reference - estimate) ** 2))
    return float(10.0 * np.log10(signal / max(error, 1e-12)))


def compute_nmse(reference, estimate, db: bool = True) -> float:
    reference = np.asarray(reference)
    estimate = np.asarray(estimate)
    numerator = float(np.sum(np.abs(reference - estimate) ** 2))
    denominator = float(np.sum(np.abs(reference) ** 2))
    value = numerator / max(denominator, 1e-12)
    return float(10.0 * np.log10(max(value, 1e-12))) if db else float(value)


def compute_papr(samples) -> float:
    samples = np.asarray(samples).reshape(-1)
    power = np.abs(samples) ** 2
    return float(10.0 * np.log10(float(np.max(power)) / max(float(np.mean(power)), 1e-12)))
